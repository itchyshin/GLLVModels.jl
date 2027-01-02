- **`fit_roweffect_gllvm` and `fit_row_random_gllvm` now fit `family = NB1()` (refs #1238).**
  Both routes used to refuse it with an `ArgumentError`. The fit has one shared `phi`, and
  `predict`, `residuals`, `confint` and the other after-fit calls work on it. Fits with the other
  families are unchanged.
