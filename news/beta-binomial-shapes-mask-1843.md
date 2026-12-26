- **Beta-binomial fits: wrong shapes and impossible counts stop with a clear error (refs #1843).**
  In `betabinomial_marginal_loglik_laplace` and its grouped version, loadings and intercepts for
  fewer traits than `Y` has dropped the extra traits from the log-likelihood with no message, and
  an `N`, `mask` or `offset` with too few columns was read past its end. These are now a
  `DimensionMismatch`, also in `getLV`. `getLV` and `predict` also refuse a count above its number
  of trials, which is what leaving out `N` gives; the message says so.
- **`getLV` and `predict` on a `BetaBinomialFit` take a `mask`.** Cells marked `false` are not used
  for the latent scores.
