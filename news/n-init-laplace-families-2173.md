- **`n_init` on the remaining one-part, two-part and mixed-family Laplace fitters (refs #2173).**
  Several binomial, ordinal, truncated, censored, zero-inflated, hurdle, delta, Gamma, Beta,
  Exponential and mixed-family fitters now take `n_init` (default `1`, which is the previous
  single-start fit), and `fit_gllvm` forwards it on these routes. Extra starts use seeded random
  loadings; a converged start ranks before an unconverged one, then the higher log-likelihood.
  AGHQ routes refuse `n_init > 1`.
