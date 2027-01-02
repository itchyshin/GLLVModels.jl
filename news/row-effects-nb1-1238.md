- **`fit_roweffect_gllvm` and `fit_row_random_gllvm` now fit `family = NB1()` (refs #1238).**
  Both routes used to refuse it with an `ArgumentError`. The fit has one shared `phi`.
  `predict`, `residuals`, `vcov` and Wald `confint` work on it; as for the other families on these
  two routes, there is no `simulate` or bootstrap. Fits with the other families are unchanged.
