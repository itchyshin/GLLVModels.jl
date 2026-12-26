- **`predict(fit, Y)` and `getLV(fit, Y)` work on the training data after `gllvm(@formula(...), Y, data; family = Normal(), pervar = true)` (refs #1417).**
  The formula builds the design itself, but the fit asked the caller for it. The fit now keeps the fitted mean of its
  training sites (new field `formula_mean`) and uses it for a `Y` of the training size. For other sites pass their
  design as `X`, also when their number is the same. A fit made with a matrix `X` still asks for `X`. An `X` that does not
  have the size of `Y` is now a `DimensionMismatch`. Estimates do not change.
