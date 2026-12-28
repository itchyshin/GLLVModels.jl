- **`getLV` and `predict` refuse a `mask`, trial count `N` or design `X` of the wrong size (refs #1219).**
  An array smaller than `Y` was read past its end and a larger one was used in part, with no message. They
  now throw a `DimensionMismatch` that names both sizes. The `mask` check covers the Poisson, Binomial, NB,
  Beta, Gamma and zero-truncated count fits; `N` is checked for Binomial and covariate fits, and `X` for
  covariate fits. `N` on a Poisson fit is still ignored.
