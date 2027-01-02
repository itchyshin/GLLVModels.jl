- **`nobs(fit, Y)` and `bic(fit, Y)` take an optional `weights` matrix (refs #1538).** With it, each
  observed cell with positive weight counts once, and `bic` of a weighted Poisson fit scores the
  stored weighted objective. Without the keyword the results are unchanged.
- **`stderror(fit)` on a fit that needs `Y` now says so.** It raises an `ArgumentError` naming
  `stderror(fit, Y)` instead of a `MethodError` (refs #1585).
