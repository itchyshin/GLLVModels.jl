- **Ordinal, species-covariate and zero-inflated binomial (`fit_zib_gllvm_cov`) fits on extreme covariate scales are fixed, and non-finite
  fixed-coefficient input is refused.** A covariate with a spread near `1e160` or larger, or
  `1e-170` or smaller, overflowed or underflowed when scaled and was left as it was; such a fit
  could end at a much lower log-likelihood, for species-covariate fits with `converged = true`.
  It is now scaled and matches the fit on ordinary units. Ordinary covariates are unaffected.
  A `NaN` or `Inf` start value for a free coefficient used to end in `converged = false` with a
  `NaN` log-likelihood; it is now an `ArgumentError`, as are non-finite `β_fixed` indices. A covariate
  column so large that its sum over sites overflows (for example a constant `1e308`) used to be
  fitted unscaled, to meaningless slopes; these three fitters now refuse it.
