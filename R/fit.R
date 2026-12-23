# The two models differ only in which columns of the Gram matrix are used.
features <- function(x) {
  x <- as.matrix(x)
  if (!is.numeric(x) || !nrow(x) || !ncol(x) || any(!is.finite(x)))
    stop("Supply a nonempty numeric matrix with finite values.")
  storage.mode(x) <- "double"
  x
}

check_scalar <- function(value, name, positive = TRUE, integer = FALSE) {
  if (!is.numeric(value) || length(value) != 1L || !is.finite(value) ||
      (positive && value <= 0) ||
      (integer && (value != floor(value) || value > .Machine$integer.max)))
    stop("Invalid ", name, ".")
}

kernel_matrix <- function(x, centers, spec) {
  if (ncol(x) != ncol(centers)) stop("Feature counts differ.")
  if (spec$kernel == "polynomial")
    return((tcrossprod(x, centers) + spec$c)^spec$d)
  if (spec$kernel == "sigmoid") {
    a <- sweep(x, 2L, spec$center)
    b <- sweep(centers, 2L, spec$center)
    return(tanh(tcrossprod(a, b) + spec$c))
  }
  # Accumulate distances coordinate by coordinate. This also handles
  # one-column inputs, one center and single-row prediction batches.
  distance <- matrix(0, nrow(x), nrow(centers))
  for (j in seq_len(ncol(x))) {
    delta <- outer(x[, j], centers[, j], "-")
    distance <- distance + if (spec$kernel == "RBF") delta^2 else abs(delta)
  }
  if (spec$kernel == "RBF") exp(-distance / (2 * spec$sigma2))
  else exp(-distance / sqrt(spec$sigma2))
}

training_problem <- function(y, x, kernel, lambda, sigma2, c, d, tol, max_iter) {
  x <- features(x)
  if (!(is.numeric(y) || is.logical(y)) || length(y) != nrow(x) ||
      !all(y %in% 0:1) || length(unique(as.numeric(y))) != 2L ||
      (!is.null(dim(y)) && NCOL(y) != 1L))
    stop("Supply one 0/1 label per row, with both classes present.")
  if (length(kernel) != 1L || !is.character(kernel) ||
      !kernel %in% c("polynomial", "RBF", "laplace", "sigmoid"))
    stop("Choose polynomial, RBF, laplace or sigmoid.")
  check_scalar(lambda, "lambda")
  check_scalar(sigma2, "sigma2")
  check_scalar(c, "c", positive = FALSE)
  if (kernel == "polynomial" && c < 0) stop("Polynomial c must be nonnegative.")
  check_scalar(d, "d", integer = TRUE)
  check_scalar(tol, "tol")
  check_scalar(max_iter, "max_iter", integer = TRUE)
  spec <- list(x = x, kernel = kernel, lambda = lambda, sigma2 = sigma2,
               c = c, d = d, center = colMeans(x))
  gram <- kernel_matrix(x, x, spec)
  if (any(!is.finite(gram))) stop("Nonfinite kernel values. Rescale the features.")
  if (kernel == "sigmoid") {
    # An indefinite Gram matrix makes the quadratic penalty unbounded below.
    ev <- eigen(gram, symmetric = TRUE, only.values = TRUE)$values
    if (min(ev) < -1e-10 * max(1, abs(ev)))
      stop("Indefinite sigmoid kernel. Choose a different kernel or parameters.")
  }
  list(spec = spec, y = as.numeric(y), K = gram, tol = tol, max_iter = max_iter)
}

objective <- function(design, penalty, y, lambda) {
  loss <- function(alpha) {
    eta <- drop(design %*% alpha)
    # Stable softplus, even for large positive logits.
    data_loss <- mean(pmax(eta, 0) - y * eta + log1p(exp(-abs(eta))))
    data_loss + lambda / 2 * sum(alpha * (penalty %*% alpha))
  }
  gradient <- function(alpha) {
    residual <- stats::plogis(drop(design %*% alpha)) - y
    drop(crossprod(design, residual) / length(y) + lambda * (penalty %*% alpha))
  }
  list(loss = loss, gradient = gradient)
}

fit_basis <- function(problem, ids, start = numeric(length(ids))) {
  obj <- objective(problem$K[, ids, drop = FALSE],
                   problem$K[ids, ids, drop = FALSE],
                   problem$y, problem$spec$lambda)
  fit <- stats::optim(start, obj$loss, obj$gradient, method = "BFGS",
                      control = list(maxit = problem$max_iter, reltol = problem$tol))
  if (fit$convergence != 0L || !is.finite(fit$value))
    stop("BFGS failed to converge. Increase max_iter or rescale the data.")
  fit
}

probabilities <- function(object, newx, centers) {
  x <- features(newx)
  if (!is.null(colnames(x)) && !is.null(colnames(centers)) &&
      !identical(colnames(x), colnames(centers)))
    stop("Feature names or order differ from training.")
  stats::plogis(kernel_matrix(x, centers, object) %*% object$alpha)
}

prediction_data <- function(newx, supplied, ...) {
  dots <- list(...)
  if (!length(dots)) return(newx)
  if (!supplied && identical(names(dots), "newdata")) return(dots$newdata)
  stop("Supply newx or newdata, with no additional arguments.")
}
