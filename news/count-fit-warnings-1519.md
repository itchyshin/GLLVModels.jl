- **`fit_hurdle_poisson_gllvm` warns about a species with no non-zero count (refs #1519).** Neither
  intercept of such a species can be estimated, although the fit can report `converged = true`.
  No estimate changes.
- **Negative-binomial fits with covariates: the warning at the Poisson limit is corrected
  (refs #1603).** It said that the other estimates are unaffected. The latent loadings can take up
  overdispersion there, and the warning now says so. No estimate changes.
