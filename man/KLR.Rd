\name{KLR}
\alias{KLR}
\alias{IVM}
\title{Fit full or sparse kernel logistic regression}
\description{
Fit binary classifiers using every training observation as a center (KLR)
or greedily choose a subset of centers (IVM). Both use every label.
}
\usage{
KLR(y, x, kernel = "polynomial", lambda = 0.01, sigma2 = 1,
    c = 1, d = 3, tol = 1e-6, max_iter = 1e5)

IVM(y, x, kernel = "polynomial", lambda = 0.01, sigma2 = 1,
    c = 1, d = 3, tol = 1e-6, max_iter = 1e5,
    max_vectors = NROW(x), min_gain = 0.001)
}
\arguments{
  \item{y}{A binary vector or single column with both 0 and 1 present.}
  \item{x}{A finite numeric matrix or data frame with observations in rows.}
  \item{kernel}{One of \code{"polynomial"}, \code{"RBF"}, \code{"laplace"} and
  \code{"sigmoid"}. The sigmoid option is experimental.}
  \item{lambda}{Positive penalty weight for the mean logistic loss.}
  \item{sigma2}{Positive squared bandwidth for RBF and Laplace kernels.}
  \item{c}{Offset for polynomial or sigmoid kernels. Nonnegative for polynomial.}
  \item{d}{Positive integer polynomial degree.}
  \item{tol}{Positive relative objective tolerance passed to BFGS.}
  \item{max_iter}{Positive integer iteration limit per BFGS optimization.}
  \item{max_vectors}{Maximum number of centers, between one and the sample size.}
  \item{min_gain}{Stop after an addition when the loss reduction divided by
  the new penalized loss falls below this threshold. Zero disables early stopping.}
}
\details{
With Gram matrix K and selected row indices S, the linear predictor is
K[, S] times the coefficient vector. The penalty is half of lambda times
the quadratic form with matrix K[S, S]. No separate intercept is fitted.
RBF uses squared Euclidean distance divided by twice sigma2 and Laplace
uses Manhattan distance divided by the square root of sigma2 in the negative
exponent. The sigmoid uses centered features and rejects indefinite Gram matrices.
IVM evaluates every remaining candidate at every step and retains the best addition.
The full training matrix is kept for in-sample prediction.
}
\value{
An object of class \code{KLR} or \code{IVM} containing the training matrix
\code{x}, kernel settings, training column means, coefficients \code{alpha}
and penalized mean loss \code{NLL}. KLR includes optimizer evaluation counts.
IVM includes centers \code{S}, selected row indices \code{S_ind},
\code{loss_path} and \code{stop_reason} (min_gain, all_vectors or max_vectors).
The legacy \code{convergence} flag equals one only for the min_gain rule.
Optimizer failures raise an error.
}
\seealso{\code{\link{predict.KLR}}}
\examples{
x <- matrix(c(-2, -1, 1, 2), ncol = 1)
y <- c(0, 0, 1, 1)
full <- KLR(y, x, "RBF")
small <- IVM(y, x, "RBF", max_vectors = 2)
round(predict(full), 3)
small$S_ind
}
