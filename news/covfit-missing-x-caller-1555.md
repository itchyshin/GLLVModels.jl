- **`stderror`, `coeftable` and `coef_table` name themselves when `X` is missing (refs #1555).** On a fit
  with a covariate design, calling one of them without `X` stopped with a message about `confint`.
  The call still raises an `ArgumentError`; only the message changes.
