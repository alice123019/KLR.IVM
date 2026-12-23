# KLR.IVM 0.2.0

December 2026 · Reproducibility update to the 2022 course project

- The two classifiers now share the kernel builder and loss function. The gradient uses the same mean scaling and penalty sign as the objective. Stable softplus avoids overflow for large positive logits.
- RBF and Laplace kernels have unit self-similarity in the penalty matrix. The sigmoid option centers with the training means and checks the training matrix before optimization.
- Each import vector fit can stop at a fixed number of centers. The last training row is eligible. Exhausting the candidates keeps the fitted coefficients and requested polynomial degree.
- The original positional order is `y, x`. The fitting functions now return S3 objects and support both `predict(fit, newx)` and the named prediction functions. Predictions retain their one-column matrix shape. Inputs and optimizer termination are checked. Refit models made with version 0.1.0.
- The package no longer requires `pdist`. Only the fitting and prediction functions are exported. The convergence tolerance now controls relative loss rather than an absolute loss threshold.
- The examples, tests and figures were prepared with coding-assistant support. Reported numbers were recomputed from synthetic data using this revision.
