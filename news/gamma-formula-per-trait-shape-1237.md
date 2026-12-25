- **`gllvm(@formula(y ~ 1), ...; family = Gamma())` fits one shape per trait.** It used to
  fit one shared shape, while `y ~ 1 + x` fitted one per trait, so comparing the two mixed
  the covariate with a change of dispersion model. Both now have one shape per trait, as in
  gllvmTMB, and the log-likelihood, the degrees of freedom and the estimates of `y ~ 1`
  Gamma fits change. Add `disp_group = nothing` for the old fit. `y ~ 1` fits
  with another link (`IdentityLink()`, `InverseLink()`) keep one shared shape, and so do
  `fit_gllvm` and `fit_gamma_gllvm` (#1237).
