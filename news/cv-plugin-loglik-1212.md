- **`cv_gllvm` docs: `loglik` is a plug-in log-density, and the `:random` note on `residual_std` is
  corrected (refs #1212).** `CVResult.loglik` and `fold_logliks` score each held-out cell at one
  estimated latent score (0 for a held-out site), or, for a held-out species, at the mean intercept
  of the training species (with `X`, at the mean from `X`) with no latent term. They are not marginal
  predictive log-densities, and the docstrings now say so. The `:random` note no longer says that a
  Gaussian fold fit fills in the held-out cells. Its example values for `residual_std` were measured
  again and now come with the simulated design, because the value depends on the loadings. Only text
  changed; the returned values are the same.
