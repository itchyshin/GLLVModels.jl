- **`nobs(fit, Y; mask)` and `bic(fit, Y; mask)` for `OrderedBetaFit`, `QuadraticFit` and `MixedFamilyFit` refuse a wrong-size mask (refs #1149).**
  A mask whose size differs from `Y` was counted as given, so a 7 x 60 mask on a 6 x 60 response
  reported 420 observations and `bic` used that count. It now throws `DimensionMismatch`. A mask of
  the right size behaves as before.
