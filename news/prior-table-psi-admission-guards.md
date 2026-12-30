- **Malformed prior tables, unique-variance priors and sparse precision matrices stop with a named error.** Blank or
  non-text names, a matrix or string given as names, a `loading_ridge` of `NaN` or `-Inf`, a non-finite Gamma rate and
  corrupt sparse storage are refused, where some gave an obscure failure or a silent wrong value. With a Gaussian prior
  table, `response_names` must now be a vector or tuple of strings or symbols: a generator, which used to be accepted,
  is refused.
