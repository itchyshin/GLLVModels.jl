- **`vcov` on a covariate fit without `X` names `vcov` and the missing design (refs #1555).** It used to
  stop with a message about `confint`. This covers fits from `fit_gllvm_cov`, the grouped-dispersion
  covariate fits, the per-trait ordinal covariate fit and the zero-inflated covariate fits.
