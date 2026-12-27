- **Phylogenetic Beta fits with latent-variable predictors no longer report a stalled fit as converged (refs #1816).** `converged` now uses the same verdict as the
  binomial, NB2 and Gamma fits, which also checks the gradient. Estimates, log-likelihood and iteration count are unchanged; only the `converged` flag can differ.
