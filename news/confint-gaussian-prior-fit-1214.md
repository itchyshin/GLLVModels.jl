- **`confint`, `vcov`, `profile_ci`, `tmbprofile_wrapper`, `bootstrap_ci`: a Gaussian prior-table fit is refused.** `fit_gllvm(Y; family = Normal(), K = 0, priors = table)` returns a penalised (MAP) estimate. `confint(fit, Y)` took the Hessian of the unpenalised likelihood at that estimate and reported `pd_hessian = true`; `profile_ci` returned `:profile` after a negative-deviance warning; `bootstrap_ci` returned all-`NaN` bounds. These calls, and the derived-quantity and `bootstrap_Sigma_r` routes that share the check, now raise an `ArgumentError` that says to refit without `priors`, as the priors page states and as the Binomial and covariate prior routes already do.
  Every non-empty prior table is refused, including a very wide prior under which the estimate
  and its curvature are close to the unpenalised ones. `stderror`, `coeftable`, `coef_table`,
  `confint_inspect`, `standard_errors`, `profile_targets`, `bootstrap_Sigma` and `loading_ci`
  (Wald methods; `method = :profile` returns an empty table, since these fits have no loadings)
  use the same check and raise too.
  `convergence_status(fit; y = Y)` does not raise. It returns the same verdict as
  `convergence_status(fit)`, which reflects the penalised fit (`:not_converged` if the search
  did not finish), and skips the curvature check, which uses the unpenalised Hessian and was
  wrong for strong priors.
  The point estimates are still reported. `tidy(fit, Y)` returns its rows with `NaN`
  `std_error`, `conf_low` and `conf_high` and one more field, `se_reason`, holding the text of
  the refusal. `summary(fit, Y)` keeps the same rows in `fixef`, reports
  `se_status = :prior_penalised` and prints the reason. `sanity_multi(fit; y = Y)` reports `max_se`
  as missing, with the reason in `max_se_reason` and in its printed report; its other checks
  are unchanged. `check_gllvmTMB` and `gllvmTMB_diagnose`, which include that result, therefore
  show the same.
