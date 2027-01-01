- **`fit_dep_gllvm`, `fit_indep_gllvm` and `fit_per_trait_random_slope_gaussian`: refuse a
  rank-deficient fixed-effect design (refs #2333, refs #2334).** `X = ones(n)` could pass the
  earlier check when `n` was large and return coefficients of order 1e13, and the per-trait
  random-slope fitter had no check: it could report `converged = true` for a column of ones or
  duplicated columns. All three now throw an `ArgumentError` when the intercept plus `X` does
  not have full column rank.
