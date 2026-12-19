# Latent gengamma, Laplace marginal, SEs (recommendation, 2026-12-07)

Status: recommendation for Shinichi. Not a maintainer decision. The draft PR
records the same points in a comment under `DECISIONS`. Nothing here is
exported, `fit_gllvm` still refuses `gengamma()`, and no existing pin,
default, or tolerance changed.

## What is pinned

All pins are REFERENCE-FORMULA. gllvmTMB `main` `79f276a56ed3c2c48fadc38c96e6e0feb514a668`
has no gengamma density (FAM-19, constructor-only), so R evaluates the same
published formulas in base R and fits them with `stats::optim`.

- Laplace marginal for `K = 1` and `K = 2` (log link). R and Julia compute the
  mode by damped Newton. For the log link the log-density has
  `d/dη = -(1 - e^w)/(Qσ)` and `d²/dη² = -e^w/σ²`, so `-Hessian = I + Λ' D Λ`
  is positive definite and the site log-joint has one mode.
- `K = 2` Gauss–Hermite (15 nodes per dimension, tensor product).
- Fixed-`Q` Laplace fits for `K = 1` and `K = 2`. Fixing `Q` removes the
  flat `(σ, Q)` ridge that stopped the free-`Q` `K = 1` GH fit from being pinned.
- Free-`Q` `K = 1` Laplace fit: loglik, β, Λ, σ are pinned.
- Wald SEs for the `K = 1` fixed-`Q` Laplace fit and for the `K = 0`
  independent-trait fit.
- NB2 mixture on a well-separated sample (n = 400, log_ratio 1.79, p 0.28).

## Recommendation

1. Keep everything unexported. A public latent gengamma needs a name decision
   and a `fit_gllvm` route. `fit_gllvm` keeps refusing `gengamma()`.
2. Do not compare Laplace with Gauss–Hermite. They are different integration
   rules. Gap on these samples: 0.517 (K=1, n=80) and 2.126 (K=2, n=100).
3. Free-`Q` `K = 1`: do not pin `Q`. Julia `converged` is false (377
   iterations) and `Q` differs from R by up to 1.474e-4 abs (5.0e-4 rel) on traits
   where `Q` is near 0.15. The loglik agrees to 2.3e-8. The `(σ, Q)` ridge is
   flat there, so asserting `Q` would mean widening the comparator.
4. `K > 2` is not implemented (R generator handles `K <= 2`).
5. SEs are on the optimiser scale (log σ, identity Q). Back-transformation
   for σ (delta method) and profile or bootstrap intervals are not done.
6. The NB2 mixture components are identifiable only on larger or better
   separated samples. The earlier `n = 80` collapse remains unpinned.
