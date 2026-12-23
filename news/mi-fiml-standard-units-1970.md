- **`fit_gaussian_mi_fiml`: the fit no longer depends on the units or origin of `y`, `x` or `Z` (refs #1970, #2070).**
  The optimiser now works in standard units. `x` and each column of `Z` are centred and divided by
  their SD. `y` is centred by trait and divided by one common scale, its spread about the lines on `x`.
  The estimates, the conditional modes in `eblup_x` and `logLik` are mapped back exactly to the units of
  the data. Before, a refit with `x` in thousandths or in thousands usually stopped short of the maximum
  with `converged = false`, and a refit with `x` or `y` in millionths could report `converged = true` far
  below it.
  In ordinary units the fit agrees with the old one within optimiser tolerance. The exception is a
  likelihood with two local maxima, where the fit can now end on the other one. A run that the
  optimiser does not finish can still differ between units; in simulation that happened only with a
  slope of 500 or more residual SDs of `y` per SD of `x`. `g_tol` applies to the gradient in standard
  units. A complete `y` stored as `Matrix{Union{Missing,Float64}}` is accepted (it stopped with a
  `MethodError`), and a constant column of `Z` gets the coefficient 0.
