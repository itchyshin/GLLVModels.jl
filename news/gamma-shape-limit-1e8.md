- **Gamma fits: a shape of `1e8` or more is now reported as not converged, as in gllvmTMB.**
  Applies to `fit_gamma_gllvm`, `fit_gamma_gllvm_grouped` and `fit_gamma_gllvm_grouped_cov`
  (before: above `1e12`). The estimates and log-likelihoods do not change. Near-deterministic
  data whose large shape is well identified are now not converged too. Beta is unchanged.
  What you see: `converged = false` (also in `summary`, the printed fit, `sanity_multi`,
  `check_gllvmTMB`, `gllvmTMB_diagnose`, the `converged` row of `diagnostic_table` and the R bridge
  result), a warning that names the limit (in place of the "above 1e5" warning), and a warning from
  `aic`, `bic` and `loglikelihood` that the fit did not converge. `confint` (Wald, the default),
  `vcov`, `stderror` and `coeftable` refuse such a fit; through the R bridge, without `X_lv`,
  `ci_method = "wald"` makes the whole call fail. Unchanged: profile and bootstrap intervals,
  `confint_lv_effects` (all methods; bootstrap refits are not dropped for the limit), and the `K`
  that `select_lv` chooses, its `pdHess` flag and `require_converged = true`. `select_lv` shows
  `conv = FALSE` for such a rank and says in `attempts` that it finished at a limit.
