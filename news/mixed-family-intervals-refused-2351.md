- **Mixed-family fits: `confint`, `vcov`, `stderror` and `coeftable` say that intervals are not available (refs #2351).**
  Each raised a bare `MethodError`, with or without `Y`. They now raise an
  `ArgumentError`, as does `coef_table(fit, Y)`. No interval method was added.
