- **`predict(fit, Y)` and `getLV(fit, Y)` work on the training data after `gllvm(@formula(...), Y, data; family = Normal(), pervar = true)` (refs #1417).**
  The formula builds the design itself, but the fit asked the caller for it. A `GaussianPerVarFit` now keeps the design it
  was fitted with (new fields `X` and `n`), also when you passed `X` as a matrix, and uses it for a `Y` with the training
  number of sites. For other sites pass their design as `X`, also when their number is the same. An `X` that does not have
  the size of `Y` is now a `DimensionMismatch`. Estimates do not change.
