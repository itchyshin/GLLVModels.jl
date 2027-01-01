- **`communality`, `correlation`, `link_residual` and `sigma_y_site` work on NB2 fits with one dispersion per group or trait (refs #1497).** They used to stop with a `MethodError`. Each trait uses the dispersion of its own group, `trigamma(r)`, as gllvmTMB does.
  When a group's `r` is very large (no more spread than a Poisson), that residual is close to 0 and the communality close to 1, as already happens for the shared-dispersion NB2 fit.
  `extract_communality(fit, Y)` and `extract_correlations(fit, Y)` now also accept these fits, the grouped Gamma and Beta fits and the Student-t fit.
