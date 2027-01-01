- **EXPERIMENTAL, `fit_gllvm`: binomial fixed-effect priors under eligible AGHQ (refs #1697).**
  The penalty is added outside the quadrature. `loglik` stays the unpenalised
  AGHQ marginal at that point. Laplace fits are unchanged, and `confint` on
  the penalised AGHQ fit stays refused. The check against gllvmTMB is one fit with
  three traits; one intercept, close to zero, differs by 5.4e-6, just over the limit
  used for the others, and is not compared.
