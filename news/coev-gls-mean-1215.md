- **`fit_coevolution_gaussian` and `fit_coevolution_blockna` estimate a free mean per trait (decision G9, Q-F18-4; see #2005).** The trait means are
  estimated by generalised least squares under the species kernel and profiled out of the
  matrix-normal likelihood (maximum likelihood, not REML), instead of being fixed at zero.
  Adding a constant to a trait now changes only its mean (`Y .+ 100` used to give a different
  `logLik` and `σ`, or a `PosDefException` in `fit_coevolution_blockna`). The returned
  NamedTuple gains a field `mu` (length-`T` trait means); `Λ`, `σ`, `logLik`, `converged`
  keep their names and meaning, but `logLik` and the estimates on un-centred data change.
  `fit_coevolution_blockna` is now optimised over `σ`, not `log σ`: when the likelihood is
  highest at `σ = 0` (common with `d` equal to the traits per lineage) the fit used to creep
  along a flat ridge and could end with `converged = false`; it now converges in tens of
  iterations and `σ` is zero to rounding. A few fits reach a different maximum.
