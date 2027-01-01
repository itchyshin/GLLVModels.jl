- **Masked Gaussian fits through the bridge estimate the trait means.** `bridge_fit` with
  `family = "gaussian"` and a `mask` fixed each trait mean at its average over the observed
  cells, which is not the maximum-likelihood mean, so the log-likelihood was too low (by 0.03
  to 0.31 in the runs of the report) and did not match gllvmTMB. The means are now estimated
  together with the loadings. `alpha`, `loglik`, AIC, BIC and the loadings of such fits
  change; fits of complete data do not (#1159).
