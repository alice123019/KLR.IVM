\name{predict.KLR}
\alias{predict.KLR}
\alias{predict.IVM}
\title{Predict the probability of class one}
\description{Evaluate a fitted kernel classifier on the training rows or new observations.}
\usage{
\method{predict}{KLR}(object, newx = object$x, ...)
\method{predict}{IVM}(object, newx = object$x, ...)
}
\arguments{
  \item{object}{A fitted \code{KLR} or \code{IVM} model.}
  \item{newx}{Numeric feature matrix with the same column order as training.
  Use \code{drop = FALSE} to keep a single row as a matrix.}
  \item{...}{The alternative name \code{newdata} is accepted in place of
  \code{newx}. Other arguments are rejected.}
}
\value{A one-column matrix of predicted probabilities, one per input row.}
\examples{
x <- matrix(c(-2, -1, 1, 2), ncol = 1)
fit <- KLR(c(0, 0, 1, 1), x, "RBF")
predict(fit, newx = matrix(c(-1.5, 1.5), ncol = 1))
}
