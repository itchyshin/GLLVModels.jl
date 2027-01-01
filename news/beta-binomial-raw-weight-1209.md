- **Beta-binomial log-likelihoods use the raw curvature of every cell.** The Laplace
  log-likelihood of `fit_beta_binomial_gllvm`, `fit_beta_binomial_gllvm_grouped` and
  `fit_beta_binomial_gllvm_grouped_cov` replaced negative cell weights by a tiny positive
  number, which made it wrong whenever some counts lie far from their fitted mean. It now
  uses the weights as they are, so the log-likelihood and the estimates of such fits
  change; fits without such cells keep their values. Every fit with such cells now gives
  a warning that counts them; the refits of a bootstrap interval do not repeat it.
  `converged` is not affected by it (#1209).
