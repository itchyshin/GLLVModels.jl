- **`fit_gllvm`: binomial fixed-effect priors under eligible AGHQ (refs #1649).**
  The penalty is added outside the quadrature. `loglik` stays the unpenalised
  AGHQ marginal at that point. Laplace fits are unchanged, and `confint` on
  the penalised AGHQ fit stays refused.
