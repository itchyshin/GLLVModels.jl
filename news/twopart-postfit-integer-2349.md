- **Post-fit calls on zero-inflated and hurdle count fits now name a non-integer response (refs #2349).**
  For ZIP, ZINB, ZIB (with and without covariates), hurdle-Poisson and hurdle-NB fits, `getLV`,
  `predict`, `residuals` and the calls built on them stopped with a bare `InexactError`. They now
  raise the fitters' `ArgumentError`, which says that counts must be whole numbers. Calls that
  returned a value before still return it.
