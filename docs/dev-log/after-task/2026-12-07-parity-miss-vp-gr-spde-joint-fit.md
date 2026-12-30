# After-task: miss_VP_gr from-scratch joint SPDE fit on R's mesh (2026-12-07)

## Goal

Fit R's `spatial_indep(0 + trait | coords)` model from scratch in Julia on the saved fmesher mesh, and compare logLik, κ, and `sigma_eps` with R. The comparator is `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`. τ₃ is not identified and is not asserted.

## What landed

This is a test and dev-log change only. No `src/` change. `VP(::TwoLevelFit)`, the `phylo_latent` / `phylo_indep` exports, and every existing pin are unchanged.

`test/auto/test_parity_miss_VP_gr.jl` gains the testset "Julia joint SPDE fit from scratch on R's mesh":

- `spde_fem` and `spde_projector` run on the saved 44 nodes, 58 triangles, and the saved lon/lat. The Julia projector is checked against R's saved 48 × 44 `A` element by element (max abs 1.2e-17).
- The joint objective is the sum over traits of `spde_gaussian_marginal_loglik(y_t, A_t, spde_precision(Cdiag, G, κ, τ_t), σ²; μ = μ_t)`. κ and σ² are shared across traits; τ and μ are per trait. `θ = [log κ, log τ₁..₃, log σ², μ₁..₃]`.
- The start is built from the data, not from R's estimates. κ₀ gives a practical range of half the data diagonal. Each τ₀ makes the field variance `1/(4π κ² τ²)` half that trait's sample variance. σ²₀ is half the mean trait variance, and μ₀ is each trait's mean. The optimiser is L-BFGS with BackTracking(3), a finite-difference gradient, `g_tol = 1e-8`, and up to 2000 iterations.
- Asserted: joint logLik against `loglik_spde` and `loglik_spatial_indep`, κ, `sigma_eps`, and `b_fix`.

## Evidence

Julia 1.10.14 with `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `JULIA_NUM_THREADS=4`. R was not re-run. The fixture provenance is R 4.6.0, gllvmTMB `1763c294b874ef2eb55dac73383d157d5200b7f5`, and seed `20261206`.

| Quantity | Julia | R | abs diff | allowance | Asserted |
| --- | --- | --- | --- | --- | --- |
| projector `A` (max over entries) | — | — | 1.2e-17 | ≥ 1e-6 | yes |
| joint logLik | -41.0467174533 | -41.0467317678 | 1.43e-5 | 4.1e-3 | yes |
| κ | 11.2372463 | 11.2377946 | 5.48e-4 | 1.12e-3 | yes |
| `sigma_eps` | 0.41199303 | 0.41198945 | 3.58e-6 | 4.2e-5 | yes |
| μ (`b_fix`, max) | — | — | 3.8e-7 | ≥ 1.0e-6 | yes |
| τ₁ | 0.03273900 | 0.03273633 | 2.67e-6 | 4.3e-6 | no |
| τ₂ | 0.05255988 | 0.05255508 | 4.80e-6 | 6.3e-6 | no |
| τ₃ | 1977.6 to 2877.5 | 11.89 | — | — | no (not identified) |

Three starts gave the same logLik, κ, and σ to within 1e-7 relative: practical range set to half the diagonal, range set to a fifth of the diagonal, and κ₀ = 1. Julia's logLik is higher than R's by 1.43e-5. The gap comes from τ₃: Julia keeps climbing the flat ridge, while R stops at 11.89.

The command `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4 julia --project=. --startup-file=no test/auto/test_parity_miss_VP_gr.jl` gave **58 passed, 0 failed** (52 passed at `7654e9b17`). The neighbouring test `test/test_spde_fit.jl` passed 7/7 under the same caps. The full `Pkg.test()` was not run.

## Not asserted

τ₁ and τ₂ fall inside the comparator, but they use 62% and 76% of the allowance. They move with the point where the optimiser stops along the τ₃ ridge, so they are reported here and not pinned. τ₃ is not identified, because trait 3's spatial variance is near zero.

## Rose verdict: PASS WITH NOTES

The row stays **PARTIAL**. Every identified numeric quantity in the fixture now matches. The joint SPDE pin uses Julia primitives inside the test, because Julia has no public multi-trait `spatial_indep` fitting route (`spde(...)` is still marker-only). Julia `VP()` is not defined for the sources fit that matches R's VP model. No tolerance, default, export, or guard was edited.
