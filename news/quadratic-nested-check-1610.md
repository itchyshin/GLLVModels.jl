- **`fit_quadratic_gllvm`: a fit that ends below the linear fit it contains is no longer `converged` (refs #1244, #1610).**
  The check runs for Poisson, NB2, Gamma, Beta and binomial responses. It changes only the
  `converged` flag, not the estimates. Each quadratic fit now also runs one linear fit,
  whose own warnings are not shown.
