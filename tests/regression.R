library(KLR.IVM)
same <- function(x, y, tol = 1e-7)
  isTRUE(all.equal(x, y, tolerance = tol, check.attributes = FALSE))
fails <- function(expr) inherits(try(force(expr), silent = TRUE), "try-error")

x <- cbind(a = c(-1.2, -0.8, -0.2, 0.3, 0.6, 1.2), b = c(0, 1, 1, 0, 1, 0))
y <- c(0, 0, 1, 0, 1, 1)
# Compare the analytical gradient to a central difference on a reduced basis.
G <- exp(-as.matrix(dist(x))^2 / 2)
ids <- c(2, 4, 6)
obj <- KLR.IVM:::objective(G[, ids], G[ids, ids], y, 0.03)
a <- c(0.8, -0.6, 0.1)
fd <- apply(diag(3) * 1e-5, 2, function(h)
  (obj$loss(a + h) - obj$loss(a - h)) / 2e-5)
stopifnot(same(fd, obj$gradient(a)), is.finite(obj$loss(1e5 * a)))
for (kernel in c("polynomial", "RBF", "laplace")) {
  full <- KLR(y, x, kernel, tol = 1e-11)
  sparse <- IVM(y, x, kernel, max_vectors = 3, min_gain = 0)
  stopifnot(identical(dim(sparse$S), c(3L, 2L)),
            same(sparse$S, x[sparse$S_ind, ]), !anyDuplicated(sparse$S_ind),
            all(diff(sparse$loss_path) <= 1e-8), sparse$stop_reason == "max_vectors")
  for (fit in list(full, sparse)) {
    p <- predict(fit)
    stopifnot(identical(dim(p), c(6L, 1L)), all(p >= 0 & p <= 1),
              same(p, predict(fit, newdata = x)),
              same(p[1], predict(fit, x[1, , drop = FALSE])[1]),
              same(p[c(5, 2, 3), ], drop(predict(fit, x[c(5, 2, 3), ]))))
  }
}
# Known kernel values at a point held outside the training matrix.
new <- matrix(c(0.15, 1.6), nrow = 1)
for (kernel in c("polynomial", "RBF", "laplace")) {
  fit <- KLR(y, x, kernel, sigma2 = 0.49, d = 2, c = 0.3)
  delta <- sweep(x, 2, drop(new))
  k <- switch(kernel, polynomial = (x %*% t(new) + 0.3)^2,
              RBF = exp(-rowSums(delta^2) / 0.98),
              laplace = exp(-rowSums(abs(delta)) / 0.7))
  stopifnot(same(predict(fit, new)[1], plogis(sum(k * fit$alpha))))
}
# Two observations exercise the former full-basis fallback.
z <- matrix(c(-1, 1), ncol = 1)
for (kernel in c("polynomial", "RBF", "laplace", "sigmoid")) {
  full <- KLR(0:1, z, kernel, c = 0, d = 1, tol = 1e-12)
  all_rows <- IVM(0:1, z, kernel, c = 0, d = 1, tol = 1e-12, min_gain = 0)
  stopifnot(length(all_rows$alpha) == 2, all_rows$stop_reason == "all_vectors",
            same(predict(full), predict(all_rows), 1e-5))
}
one <- IVM(y, x, "RBF", max_vectors = 1)
stopifnot(identical(dim(one$S), c(1L, 2L)), nrow(predict(one)) == nrow(x),
          IVM(y, x, "RBF", min_gain = 100)$stop_reason == "min_gain",
          fails(KLR(y[-1], x)), fails(KLR(y, x, "unknown")), fails(KLR(y, x, lambda = 0)),
          fails(KLR(y, x, "sigmoid")), fails(KLR(rep(0, 6), x)),
          fails(IVM(y, x, max_vectors = 7)), fails(predict(one, x[, 2:1])),
          fails(predict(one, newx = x, newdata = x)), fails(predict(one, matrix(1))),
          fails(predict(one, matrix(c(1, Inf), nrow = 1))))
