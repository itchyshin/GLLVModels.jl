- **Known-V meta-analysis (`_fit_gaussian_known_v`, internal): a heterogeneity variance of zero is reported as not converged, without a standard error (refs #2019).**
  When the data show no variation beyond the known `V`, `sigma2` ends at its lower limit, zero.
  The fit used to say `converged = true` with a meaningless standard error (for example
  `se_log_sigma = 81377`). It now returns `converged = false`, `NaN` for `se_log_sigma` and
  `se_sigma2`, and one warning that names `sigma2`. `beta`, `se_beta`, `sigma2` and `loglik` are
  as before. This is common: about 6 in 10 simulated meta-analyses of 10 or 40 studies without
  extra variation end there. The limit follows the size of `V`, so a zero is also recognised when
  the effects are in small units and `V` is large. Fits with `sigma2` above the limit are unchanged.
