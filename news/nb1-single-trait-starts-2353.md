- **`fit_nb1_gllvm_grouped`: extra starts when one species carries a factor (refs #2353).**
  The fit could stop at the lower of two optima, and `n_init` did not always reach the higher one.
  When one species carries more than 90% of a factor's squared loadings, the fit is now also
  started with that factor on each other species (at most 10), and the result is replaced only when
  its log-likelihood is higher.
