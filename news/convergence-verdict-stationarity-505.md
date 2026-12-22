- **`converged`: a search that could not move is no longer reported as converged (refs #505, #1632).**
  A line search that stops because `x` or the objective no longer changes counted as
  convergence, whatever the gradient was. A new shared rule, `_fit_verdict(res, objective)`,
  tests such a stop: it is converged only when the objective cannot be lowered near the
  stopping point by more than `max(1e-4, 100 * rounding error of the objective)`. The
  quantity tested is the attainable decrease `g' H^-1 g / 2`, so the verdict does not
  depend on the units of the data or of the parameters. A fit that stopped on its gradient
  test is not examined and costs nothing extra. Estimates, log-likelihood and iteration
  counts do not change; only the flag does. Fitters that now pass their objective:
  `fit_gaussian_gllvm` (main route), `fit_nb_gllvm`, `fit_studentt_gllvm`,
  `fit_fourthcorner_gllvm`, `fit_quadratic_gllvm` and the phylogenetic xlv fitters for
  Poisson, Beta and ordinal responses. In `fit_studentt_gllvm` a fit that loses the flag
  goes to the existing rescaled retry, as any other fit that did not converge. The maths
  is in `docs/dev-log/decisions/convergence-verdict-stationarity.md`.
