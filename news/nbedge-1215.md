- **`fit_constrained_gllvm`, `fit_gllvm_speciescov`, `fit_fourthcorner_gllvm`, `fit_roweffect_gllvm`, `fit_row_random_gllvm`: an NB2 size above 1e6 now gives `converged = false`, and its standard error is `NaN` (refs #2020).**
  Above 1e6 the NB2 size `r` is at the Poisson limit: the data show no overdispersion and the
  likelihood is flat in `r`. These fitters returned for example `r = 3.5e10` with
  `converged = true`. All estimates are kept and one warning names `r`. The Wald intervals
  (`confint_constrained`, `confint_speciescov`, `confint_fourthcorner`, and `confint` on the two
  row-effect fits) give `NaN` for `r` only; the other terms keep their standard errors, computed
  with `r` held at its estimate. In the bootstrap of a random row effect, a refit at the limit
  still counts for every other term. Gamma, Beta and NB1 fits are not affected.
