- **The remaining Wald interval routes refuse a fit that did not converge (refs #780).**
  `confint_lv_effects` (`method = :wald` and `:wald_t_unit`), `confint_speciescov`,
  `confint_fourthcorner`, `confint_rrr`, `confint_constrained`, `confint_spde_latent` (and
  `coef_table` on an SPDE latent fit), `slope_sd_ci`, `repeatability_wald_ci` (and
  `repeatability_ci` by default), `flag_unreliable_loadings` on a fit, the Wald intervals for
  derived quantities and loadings (`parm = "communality"`, `"icc"`, `"rho"`, ..., `loading_ci`
  and the `*_wald_ci` functions), and `confint` and `vcov` on a `fit_latent_unique_unit_gaussian`
  fit or a unit-tier `fit_dep_gllvm` / `fit_indep_gllvm` fit now raise the `ArgumentError` that
  contains "did not converge", as `confint(fit, Y)` does. Profile and bootstrap intervals are not
  refused. Results for a converged fit do not change. A `fit_latent_unique_unit_gaussian` fit with
  a unique SD at zero is reported as not converged, so its `confint` and `vcov` are refused too
  (the stored `fit.se` and `fit.vcov`, and `stderror(fit)`, are unchanged).
- **`bridge_fit` with `ci_method = "wald"` keeps the fit when the Wald interval is refused
  (refs #780).** Before, a fit without `X_lv` that did not converge failed the whole call. Now the
  result has every point estimate, an empty CI table and the reason in `ci_note`. With `X_lv` the
  `lv_effects_se`, `lv_effects_lower` and `lv_effects_upper` fields are left out in that case.
- **`GllvmSpeciesCovFit`, `FourthCornerFit` and `ConstrainedOrdinationFit` record `size_flagged`
  (refs #780, #2020).** A fit whose only fault is an NB2 size that the data cannot estimate keeps
  its Wald intervals, with no standard error for that size.
