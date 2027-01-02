- **`simulate(fit::GllvmCovFit, n::Integer)` now says what to pass instead (refs #1556).**
  The call already failed with a `MethodError`; it now throws an `ArgumentError` that asks for the
  covariate array: `simulate(fit, X)`. No fit, estimate or working call changes.
