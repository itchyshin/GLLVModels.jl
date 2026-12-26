- **Wald `confint` for model parameters, and `vcov`, refuse a fit that did not converge (refs #780, #1608).**
  They now raise an `ArgumentError` that contains "did not converge". Before, they returned
  intervals or a covariance matrix taken at a point that the optimiser had not confirmed as a
  maximum. `stderror`, `coef_table`, `standard_errors` and `confint_inspect`, which call them,
  raise the same error, and so does `bridge_fit` with `ci_method = "wald"` when it has no `X_lv`.
  On such a Gaussian fit, `tidy(fit, Y)` and `summary(fit, Y)` keep the estimates and show `NaN`
  standard errors, and `sanity_multi` reports `max_se = missing`.
  `select_lv(...; pd_hessian = true)` gives `missing` for a rank that did not converge.
  `confint_lv_effects`, which `bridge_fit` uses when it has `X_lv`, does not check convergence. Nor
  do `slope_sd_ci`, `repeatability_wald_ci`, `confint_spde_latent`, `confint_speciescov`,
  `confint_fourthcorner`, `confint_rrr`, `confint_constrained`, `flag_unreliable_loadings`
  called on a fit, and `confint` and `vcov` on a
  `fit_latent_unique_unit_gaussian` fit or on a unit-tier fit from `fit_dep_gllvm` or
  `fit_indep_gllvm`. Wald intervals for derived quantities and loadings
  (`parm = "communality"`, `"icc"`, `"rho"`, `loading_ci`) are refused only on a Gaussian fit that
  keeps its data record (mask, offset or `aghq`). Profile and bootstrap intervals are not refused
  for this reason, also through `bridge_fit(...; options = Dict("ci_method" => "profile"))`.
  A zero-inflated fit from `fit_zi_gllvm` that stops at the limit where its Laplace value is no
  longer usable is reported as not converged, so it is refused too. This is common in small data sets.
  Results for a converged fit do not change. A Student-t fit with an estimated `ν` above 1e6
  (`fit.nu_boundary`) is not refused, although its `converged` flag is `false`. Nor is a
  zero-inflated NB2, hurdle NB2 or row-effect fit whose only fault is an NB2 size the data cannot
  estimate (`fit.size_flagged`): only `r` has no standard error (refs #2020, #2046).
