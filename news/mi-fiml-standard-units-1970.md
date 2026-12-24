- **`fit_gaussian_mi_fiml`: the fit no longer depends on the units or origin of `y`, `x` or `Z` (refs #1970, #2070).**
  The optimiser now works in standard units. `x` and each column of `Z` are centred and divided by
  their SD. `y` is centred by trait and divided by one common scale, its spread about the lines on `x`.
  The estimates, the conditional modes in `eblup_x` and `logLik` are mapped back exactly to the units of
  the data. Before, a refit with `x` in thousandths or in thousands usually stopped short of the maximum
  with `converged = false`, and a refit with `x` or `y` in millionths could report `converged = true` far
  below it.
  A change of units of `y` means one factor for all traits, with any shift per trait.
  In ordinary units the fit agrees with the old one within optimiser tolerance, with four exceptions.
  (1) With several local maxima, or when `σ_eps` runs to 0 (`K = p - 1` and very few sites with `x` and
  every response) or `σ_x` does (observed `x` constant, or an exact linear function of `Z`), the fit can
  end elsewhere than before, and still differently in different units.
  (2) So can a run that the optimiser does not finish. That was seen with a slope of 500 or more residual
  SDs of `y` per SD of `x`, and with traits on very different scales, where the new fit can end lower than
  the old one. (3) With `K = p`, always so with one trait, the data fix `Λ Λ' + σ_eps² I` but not `σ_eps`
  and `Λ` separately, and those two change. (4) When columns of `Z` repeat each other or the intercept,
  `μ_x` and `γ` change; `μ_x + Z γ` does not.
  The loadings `Λ` are fixed only up to sign and rotation, and the new fit often returns them with
  other signs or rotated than the old one; `Λ Λ'` agrees.
  `g_tol` applies to the gradient in standard units. A complete `y` stored as
  `Matrix{Union{Missing,Float64}}` is accepted (it stopped with a `MethodError`), and a constant column of
  `Z` gets the coefficient 0.
