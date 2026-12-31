- **Gaussian fits with per-trait variances and a constant trait report `converged = false` (refs #2324).**
  This covers `has_diag = true` and `fit_gaussian_pervar_gllvm` with `fixed_residual_sd = 0`, when
  the model can fit the constant: its value is 0, the mean can reproduce it (a per-trait intercept,
  for example) or, with `has_diag`, there is a phylogenetic effect. The log-likelihood then has no
  upper limit. Estimates, log-likelihood and warnings are kept and nothing is refused. Where the
  model cannot fit the constant, `converged` is as before. Bootstrap refits are not flagged.
