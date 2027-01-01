- **`TruncatedNegBin1`: the score derivative and curvature no longer overflow at large means (refs #1664).**
  `exp(a)/expm1(a)^2` and `inv(expm1(a))`, with `a = (μ/φ) log1p(φ)`, are now evaluated through
  `exp(-a)`. Before, large `a` gave `Inf/Inf`, so the Fisher weight, the observed weight and the
  derivative of the score were not finite. The definitions, defaults and weight floor are unchanged.
