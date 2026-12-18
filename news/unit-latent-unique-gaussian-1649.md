- **`fit_latent_unique_unit_gaussian`: replicated unit-tier Gaussian latent with unique SDs (refs #1649).**
  Fits `latent(unit, d = K, unique = TRUE)` when units are observed more than once. The marginal log-likelihood is the exact Helmert within–between decomposition, and the fit returns `Sigma_B`, `Psi_B`, `sigma_eps`, and observed-Hessian standard errors.
