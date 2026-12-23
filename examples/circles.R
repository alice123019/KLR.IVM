# Run from the KLR.IVM repository root after installing the package.
library(KLR.IVM)
set.seed(615)
rings <- function(n) {
  y <- rep(0:1, length.out = n)
  angle <- runif(n, 0, 2 * pi)
  radius <- 0.68 + 0.85 * y + rnorm(n, sd = 0.25)
  list(x = cbind(x1 = radius * cos(angle), x2 = radius * sin(angle)), y = y)
}
train <- rings(64)
test <- rings(400)
full <- KLR(train$y, train$x, kernel = "RBF", sigma2 = 0.45, lambda = 0.005)
sparse <- IVM(train$y, train$x, kernel = "RBF", sigma2 = 0.45, lambda = 0.005,
              max_vectors = 8, min_gain = 0)
fits <- list(KLR = full, IVM = sparse)
score <- function(model) {
  p <- drop(predict(model, test$x))
  stopifnot(length(p) == length(test$y), all(is.finite(p)), all(p >= 0 & p <= 1))
  c(centers = length(model$alpha), errors = sum((p >= 0.5) != test$y),
    test_error = mean((p >= 0.5) != test$y), brier = mean((p - test$y)^2))
}
scores <- t(vapply(fits, score, numeric(4)))
print(round(scores, 4))
stopifnot(length(unique(sparse$S_ind)) == 8, nrow(full$x) == 64)
source("examples/plot-circles.R")
plot_circles(train, fits, scores, "figures/circles.png")
