- **`fit_lognormal_gllvm` refuses keywords for terms that its result cannot hold (refs #1914).**
  `X`, `X_lv`, `alpha_lv_init`, `K_W`, `K_phy`, `has_diag = true` and `has_phy_unique = true` were
  passed on and estimated, but the returned fit holds only the intercepts, loadings and residual
  SD. Its `loglik` was that of the larger model, and AIC counted the parameters of the smaller
  one, so do not use results from such calls. They are now an `ArgumentError` that says how to fit
  the larger model on the log scale with `fit_gaussian_gllvm`.
