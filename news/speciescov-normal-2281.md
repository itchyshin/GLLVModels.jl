- **`fit_gllvm_speciescov` accepts `family = Normal()` (refs #2281).** Species-specific covariate
  slopes are fitted through the exact Gaussian marginal, with one residual SD or, with
  `pervar = true`, one per species. `fit_gllvm_cov(family = Normal())` now raises an
  `ArgumentError` that names the Gaussian routes.
