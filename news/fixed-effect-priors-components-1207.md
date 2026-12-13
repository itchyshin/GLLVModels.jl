- **Parity: penalised objective and prior nll of fixed-effect-prior MAP fits (refs #1649).**
  Pin the gllvmTMB `optimization_nll` and `fixed_effect_prior_nll` of the
  probit-binomial and Gaussian (K = 0 and K = 1) prior fits, plus the logit and
  shared-slope fits, and the prior SDs carried into each. `confint` refusal on a
  prior-penalised fit now matches gllvmTMB, which withholds calibrated intervals
  there. Tests and fixtures only; no engine change.
