- **`confint`, `vcov`, `profile_ci`, `tmbprofile_wrapper`, `bootstrap_ci`: a Gaussian prior-table fit is refused.** `fit_gllvm(Y; family = Normal(), K = 0, priors = table)` returns a penalised (MAP) estimate. `confint(fit, Y)` took the Hessian of the unpenalised likelihood at that estimate and reported `pd_hessian = true`; `profile_ci` returned `:profile` after a negative-deviance warning; `bootstrap_ci` returned all-`NaN` bounds. These calls, and the derived-quantity and `bootstrap_Sigma_r` routes that share the check, now raise an `ArgumentError` that says to refit without `priors`, as the priors page states and as the Binomial and covariate prior routes already do.
  Every non-empty prior table is refused, including a very wide prior under which the estimate
  and its curvature are close to the unpenalised ones. `stderror`, `coeftable`, `confint_inspect`
  and `convergence_status(fit; y = Y)` use the same check and now raise too. `tidy(fit, Y)` now
  returns no fixed-effect rows, `summary(fit, Y)` has none and reports
  `se_status = :sdreport_error`, and `sanity_multi` reports `max_se` as missing.
