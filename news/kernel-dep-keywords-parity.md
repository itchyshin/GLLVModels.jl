- **`fit_kernel_dep_gllvm`: gllvmTMB's keywords.** `K` and `groups` may be passed by keyword,
  `optimizer` may be `"lbfgs"` or `"bfgs"`, and `known_sigma_eps` fixes a positive residual SD.
  - Bad matrices, group indices and controls now stop with an `ArgumentError` before fitting.
