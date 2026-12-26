- **`converged`: a search that could not move is no longer reported as converged in eight fitters (refs #505).**
  A line search that stops because `x` or the objective no longer changes counted as
  convergence, whatever the gradient was. A new shared rule, `_fit_verdict(res, objective)`,
  tests such a stop: it loses the flag when a point is found near the stopping point that
  lowers the objective by more than 1e-3 (up to 1e-2 when the objective itself is rough).
  The decrease that is there, `g' H^-1 g / 2`, does not depend on the units of the data or
  of the parameters. The search for it starts from a step in those units and can miss it, so
  `converged = true` means that no better point was found nearby, not that there is none.
  A fit that stopped on its gradient test is not examined and costs nothing extra. The rule
  itself changes only the flag: estimates, log-likelihood and iteration counts are as
  before. Fitters that now pass their objective: `fit_studentt_gllvm`, `fit_quadratic_gllvm`,
  `fit_nb_gllvm`, `fit_fourthcorner_gllvm`, `fit_gamma_gllvm_grouped`,
  `fit_gamma_gllvm_grouped_cov`, `fit_zip_gllvm_cov` and `fit_rrr_gllvm`. Every other fitter
  is unchanged. Expect more fits to read "not converged", above all `fit_zip_gllvm_cov` and
  `fit_quadratic_gllvm` fits, `fit_studentt_gllvm` fits with estimated degrees of freedom,
  and grouped Gamma, ZIP and negative binomial fits with a covariate that is not centred and
  scaled (`fit_rrr_gllvm` and `fit_fourthcorner_gllvm` centre and scale it themselves, refs
  #1882). Functions that read the flag follow it:
  `fit_studentt_gllvm` sends a fit that loses it to the existing rescaled retry, so that
  fitter can now return the retry's estimates where it returned the stalled ones;
  `select_lv` cannot choose a fit that stopped short in this way, so it can choose another
  rank, or stop with an error when no rank is left; `sanity_multi` reports the fit as not converged;
  `fit_nb_gllvm` and `fit_gamma_gllvm_grouped` with `n_init > 1` still return the start with
  the highest log-likelihood when it stalled, now with `converged = false`, unless a converged
  start is within 1e-3 of it; and
  the parametric bootstrap (`confint` and `confint_lv_effects`) leaves out a replicate whose
  refit did not converge. The maths is in
  `docs/dev-log/decisions/convergence-verdict-stationarity.md`.
