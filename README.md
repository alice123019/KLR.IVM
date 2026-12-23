# Kernel logistic regression and import vector machines in R

How many training points does a classifier need to remember to make a prediction? On two noisy rings, an import vector machine used **8 kernel centers instead of 64** and made **one additional error in 400 test cases**.

![Two probability maps for the same training sample. The full model made 21 errors and the sparse model made 22. Rings around eight points mark the selected centers.](figures/circles.png)

Both models use all 64 labels during training. Kernel logistic regression (KLR) places a kernel at every training point. The import vector machine (IVM) adds one center at a time, choosing the point that most reduces the penalized loss after refitting the coefficients. At prediction time it evaluates just those selected centers.

## Try it in R

From the root of this repository, install the package and reproduce the figure. The package and example use only R and its standard libraries. If installed, `ragg` renders the PNG.

```sh
R CMD INSTALL .
Rscript --vanilla examples/circles.R
```

The [example](examples/circles.R) generates a balanced training sample and a separate test sample with seed 615. It fixes the model settings before scoring.

| Model | Centers | Errors / 400 | Test error | Brier score |
|---|---:|---:|---:|---:|
| KLR | 64 | 21 | 5.25% | 0.0645 |
| IVM | 8 | 22 | 5.50% | 0.0722 |

The Brier score is the mean squared difference between a predicted probability and the observed 0/1 label. Lower is better. The error counts were close, but the full model also gave more accurate probabilities on this draw. See the [companion experiments](https://github.com/alice123019/KLR_IVM) for results across three data shapes and ten seeds per shape.

### A four-row example

```r
library(KLR.IVM)
x <- matrix(c(-2, -1, 1, 2), ncol = 1)
y <- c(0, 0, 1, 1)
fit <- KLR(y, x, kernel = "RBF")
round(drop(predict(fit)), 3)
# [1] 0.064 0.073 0.927 0.936

small <- IVM(y, x, kernel = "RBF", max_vectors = 2, min_gain = 0)
length(small$S_ind)
# [1] 2
drop(predict(small, newx = matrix(c(-1.5, 1.5), ncol = 1))) >= 0.5
# [1] FALSE TRUE
```

## Implementation

- [Kernel and optimizer code](R/fit.R) computes the Gram matrix, stable mean logistic loss, quadratic penalty and analytical gradient for BFGS.
- [KLR](R/KLR.R) fits the full basis. [IVM](R/IVM.R) refits each candidate subset using the previous solution as its starting point. Inspect `S_ind`, `loss_path` and `stop_reason` to follow selection.
- [Regression tests](tests/regression.R) compare gradients with finite differences, check predictions against direct kernel calculations and exercise one-row and full-basis cases. Run `Rscript --vanilla tests/regression.R` after installation.

Use a numeric matrix with rows for observations and one 0/1 label per row. `predict()` returns a one-column matrix of class-1 probabilities. The kernel choices are `"polynomial"`, `"RBF"`, `"laplace"` and `"sigmoid"`. The experimental sigmoid option rejects indefinite training Gram matrices. See `?KLR` and `?predict.KLR` for details.

Both methods form a dense training matrix. Greedy selection can cost more training time than fitting KLR. The smaller prediction basis does not imply faster training or a smaller saved model, since the fit retains the training data. These examples illustrate small synthetic problems.

## Project history

**Ziwei Tian · University of Michigan · BIOSTAT 615, 2022.** I implemented the four kernel options, fit and prediction functions, and greedy import vector selection in R. I packaged the methods and compared classifiers on simulated data.

The [2026 revision](NEWS.md) separates the original coursework from the updated numerical implementation, tests and reproducible figures. The results above use version 0.2.0. The original notebooks are preserved in the companion project.
