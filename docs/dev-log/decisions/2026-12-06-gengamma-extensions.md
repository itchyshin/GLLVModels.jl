# gengamma delta, mixture, and K=1 quadrature (recommendation, 2026-12-06)

Status: recommendation for Shinichi. Not a maintainer decision. The draft
PR records the same points in a comment under `DECISIONS proposal`. Nothing
here is exported, and no default of an existing function changed.

## What gllvmTMB actually ships

`gengamma`, `delta_gengamma`, `gamma_mix`, `lognormal_mix`, and
`nbinom2_mix` are constructors in `R/families.R` (gllvmTMB `main`
`79f276a`). The validation-debt register (FAM-19) marks them
constructor-only. `src/gllvmTMB.cpp` has no case for these names, so R
does not fit them and there is no gllvmTMB density to call. Pins in this
slice are labelled REFERENCE-FORMULA.

## Recommendation

Keep the checks unexported. `fit_gllvm` still refuses `gengamma()`.

- Delta, standard hurdle only. Occurrence probability is logistic. A zero
  contributes `log(1 - π)`. A positive contributes `log(π)` plus the
  Prentice density. The positive part is not renormalised. The
  `poisson-link` variant of `delta_gengamma` is not implemented.
- Two-component mixtures share the scale. `p` is the weight on the larger
  mean, and the mean ratio is `exp(log_ratio) + 1`. Gamma uses shape `ϕ`
  and scale `μ/ϕ`. Lognormal uses `sdlog = ϕ` and
  `meanlog = log(μ) - ϕ²/2`. NB2 uses `size = ϕ` and variance `μ + μ²/ϕ`.
- `K = 1` uses a 21-node probabilists' Gauss–Hermite rule (`z ~ N(0, 1)`,
  weights summing to 1). This is not a Laplace marginal and must not be
  compared with `marginal_loglik_laplace`. The latent sign is fixed by
  requiring the first loading to be non-negative.
- On the NB2 mixture sample the two component means collapse. Pin the
  mixture mean, the shared scale, and the log-likelihood. Do not pin
  `(μ, p, log_ratio)` or `converged` on that sample.
- On the K=1 sample, `(σ, Q)` sit on a flat ridge. The quadrature agrees
  with the R formula at a shared parameter vector. The fitted coefficient
  vector does not meet the scorecard comparator, so it is not asserted.
