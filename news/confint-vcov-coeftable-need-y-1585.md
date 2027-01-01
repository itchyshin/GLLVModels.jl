- **`confint`, `vcov` and `coeftable` on a non-Gaussian fit without `Y` say that `Y` is needed (refs #1585).**
  Leaving out the response matrix used to stop with a raw `MethodError` or `UndefKeywordError`. The message
  now names `Y` and shows the call, for example `vcov(fit, Y)`.
