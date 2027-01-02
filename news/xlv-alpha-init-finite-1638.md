- **`fit_gaussian_gllvm` refuses a non-finite `alpha_lv_init` (refs #1638).** A `NaN`, `Inf` or
  `missing` start used to end in `converged = false` with `logLik = -Inf`, or in a `MethodError`
  for `missing`. It is now an `ArgumentError` that names the entry. Fits with finite starts are
  unchanged.
