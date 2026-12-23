- **`converged`: a search that could not move is no longer reported as converged in eight fitters (refs #505).**
  A line search that stops because `x` or the objective no longer changes counted as
  convergence, whatever the gradient was. A new shared rule, `_fit_verdict(res, objective)`,
  tests such a stop: it is converged only when the objective cannot be lowered near the
  stopping point by more than `max(1e-3, 100 * rounding error of the objective)`. The
  quantity tested is the attainable decrease `g' H^-1 g / 2`, so the verdict does not
  depend on the units of the data or of the parameters. A fit that stopped on its gradient
  test is not examined and costs nothing extra. The rule itself changes only the flag:
  estimates, log-likelihood and iteration counts are as before. Fitters that now pass
  their objective: `fit_studentt_gllvm`, `fit_quadratic_gllvm`, `fit_nb_gllvm`,
  `fit_fourthcorner_gllvm`, `fit_gamma_gllvm_grouped`, `fit_gamma_gllvm_grouped_cov`,
  `fit_zip_gllvm_cov` and `fit_rrr_gllvm`. Every other fitter is unchanged. Three things
  read the flag:
  `fit_studentt_gllvm` sends a fit that loses it to the existing rescaled retry, so that
  fitter can now return the retry's estimates where it returned the stalled ones;
  `fit_nb_gllvm` with `n_init > 1` prefers a converged start; and the parametric bootstrap
  leaves out a replicate whose refit did not converge. The maths is in
  `docs/dev-log/decisions/convergence-verdict-stationarity.md`.
