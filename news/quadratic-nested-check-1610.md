- **`fit_quadratic_gllvm`: a fit that ends below the linear fit it contains is no longer `converged` (refs #1244, #1610).**
  The check runs for Poisson, NB2, Gamma, Beta and binomial responses. It changes only the
  `converged` flag, not the estimates. A shortfall of up to `10 * g_tol` (0.0001 by default)
  counts as a tie. Each quadratic fit that stops normally now also runs one linear fit, whose
  own warnings are not shown; if that fit cannot be done, a warning says that the check was
  skipped. NB2 fits with a latent factor lose the flag often when the counts show no
  overdispersion: the search then stops up to about 0.05 log-likelihood units short.
