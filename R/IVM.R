# Forward selection. Every candidate is evaluated on ALL training responses.
IVM <- function(y, x, kernel = "polynomial", lambda = 0.01, sigma2 = 1,
                c = 1, d = 3, tol = 1e-6, max_iter = 1e5,
                max_vectors = NROW(x), min_gain = 0.001) {
  problem <- training_problem(y, x, kernel, lambda, sigma2, c, d, tol, max_iter)
  check_scalar(max_vectors, "max_vectors", integer = TRUE)
  check_scalar(min_gain, "min_gain", positive = FALSE)
  if (min_gain < 0 || max_vectors > nrow(problem$K))
    stop("Require min_gain >= 0 and max_vectors <= number of rows.")

  ids <- integer()
  remaining <- seq_len(nrow(problem$K))
  alpha <- numeric()
  losses <- numeric()
  reason <- "max_vectors"
  while (length(ids) < max_vectors) {
    # Starting the new coefficient at zero preserves the previous solution.
    candidates <- lapply(remaining, function(i)
      fit_basis(problem, c(ids, i), c(alpha, 0)))
    best <- which.min(vapply(candidates, function(z) z$value, numeric(1)))
    winner <- candidates[[best]]
    ids <- c(ids, remaining[best])
    remaining <- remaining[-best]
    alpha <- winner$par
    losses <- c(losses, winner$value)
    k <- length(ids)
    if (!length(remaining)) {
      reason <- "all_vectors"
      break
    }
    if (k > 1L && (losses[k - 1L] - losses[k]) / losses[k] < min_gain) {
      reason <- "min_gain"
      break
    }
  }
  structure(c(problem$spec,
              list(S = problem$spec$x[ids, , drop = FALSE], S_ind = ids,
                   alpha = alpha, NLL = winner$value, loss_path = losses,
                   convergence = as.integer(reason == "min_gain"), stop_reason = reason)),
            class = "IVM")
}

predict.IVM <- function(object, newx = object$x, ...) {
  newx <- prediction_data(newx, !missing(newx), ...)
  probabilities(object, newx, object$S)
}
