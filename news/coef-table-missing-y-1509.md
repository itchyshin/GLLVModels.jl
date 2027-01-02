- **`coef_table(fit)` without the response matrix now says so (refs #1509).** It used to stop with a `MethodError`;
  it now throws an `ArgumentError` naming `coef_table(fit, Y)`, as `coeftable(fit)` does. Calls that ran before are unchanged.
