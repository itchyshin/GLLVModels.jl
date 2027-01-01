- **`bic(fit)` now works on complete-data Laplace scalar-μ fits (refs #1479).** These fits record
  the training site count, so `nobs(fit)` is the `p × n` cell count and `bic(fit)` equals
  `bic(fit, Y)`. Masked, `missing` or non-finite fits still ask for `Y` or `n`.
