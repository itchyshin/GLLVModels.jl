- **`cv_gllvm` docs: `loglik` is a plug-in log-density, and the `:random` note on `residual_std` is
  corrected (refs #1212).** `CVResult.loglik` and `fold_logliks` score each held-out cell at one
  estimated latent score (0 for a held-out site). They are not marginal predictive log-densities, and
  the docstrings now say so. The `:random` note no longer says that a Gaussian fold fit fills in the
  held-out cells, and its ranges for `residual_std` were measured again. Only text changed; the
  returned values are the same.
