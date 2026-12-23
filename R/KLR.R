# Full kernel logistic regression. Each training row contributes a basis function.
KLR <- function(y, x, kernel = "polynomial", lambda = 0.01, sigma2 = 1,
                c = 1, d = 3, tol = 1e-6, max_iter = 1e5) {
  problem <- training_problem(y, x, kernel, lambda, sigma2, c, d, tol, max_iter)
  fit <- fit_basis(problem, seq_len(nrow(problem$K)))
  structure(c(problem$spec, list(alpha = fit$par, counts = fit$counts,
                                  NLL = fit$value)), class = "KLR")
}

predict.KLR <- function(object, newx = object$x, ...) {
  newx <- prediction_data(newx, !missing(newx), ...)
  probabilities(object, newx, object$x)
}
