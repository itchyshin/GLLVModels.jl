# After-task: miss_VP_gr mesh logLik and phylo variance components (2026-12-06)

## Goal

Pin Julia to the mesh and variance components Antigravity stored on `3d91be0f3` in `test/fixtures/parity_miss_VP_gr/parity_miss_VP_gr.toml`. Comparator `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`. Leave a quantity unasserted when the public fitter is a different parameterisation or a component is not identified.

## What landed

Test and dev-log only. No `src/` change. `VP(::TwoLevelFit)` and the `phylo_latent` / `phylo_indep` exports are unchanged. Existing logLik, `coef_latent`, colnames, and shares pins are unchanged.

`test/auto/test_parity_miss_VP_gr.jl` adds:

- SPDE joint logLik at R's κ, per-trait τ, shared `sigma_eps`, and `b_fix`. The precision is `Q = τ² (κ⁴ M0 + 2 κ² M1 + M2)` with the saved projector `A`, and the same point evaluated with `spde_fem` / `spde_precision` on the saved 44 nodes and 58 triangles. The joint value is the sum of three `spde_gaussian_marginal_loglik` calls (one field per trait).
- Phylo `fit.loading * fit.loading'` against `Lambda_latent * Lambda_latent'` and `Lambda_rr * Lambda_rr'`, and `sqrt(residual_variance)` against `sigma_eps_latent` and `sigma_eps_rr`.

## Evidence

Julia 1.10.14. `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `JULIA_NUM_THREADS=4`. R was not re-run. Fixture provenance: R 4.6.0, gllvmTMB `1763c294b874ef2eb55dac73383d157d5200b7f5`, seed `20261206`.

| Quantity | abs diff | Asserted |
| --- | --- | --- |
| SPDE logLik, saved M0/M1/M2 and A, at R's parameters | 1.6e-13 | yes |
| SPDE logLik, `spde_precision` on the saved mesh, same parameters | 1.4e-13 | yes |
| phylo `Lambda * Lambda'` (max over entries) | 8.27e-7 | yes |
| phylo `sigma_eps` | 6.32e-8 | yes |
| phylo `sigma_eps²` | 5.17e-8 | yes |
| sum of three `fit_spde_gaussian` logLiks | 0.544 | no |
| shared-κ restart, trait-3 τ | 7.91e4 | no |

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4 julia --project=. --startup-file=no test/auto/test_parity_miss_VP_gr.jl` → **52 passed, 0 failed** (was 35/35 at `3d91be0f3`).

Neighbors, same thread caps: `test/test_spde_fit.jl` 7/7. `test/test_phylo_latent_twin.jl` in a temp env with StableRNGs → 92/92. Full `Pkg.test()` was not run.

## Not asserted

`fit_spde_gaussian` on the saved mesh, warm-started at R's κ and τ, estimates a separate κ and σ² per trait. Summed logLik `-40.50256038754559` versus R `-41.0467317678451`. κ came out 208.60, 844.78, 43.71 versus the shared 11.238; τ 1.128, 0.137, 23.55 versus 0.0327, 0.0526, 11.89; σ 0.762, 0.581, 0.402 versus the shared 0.412.

A joint objective with one κ and one σ_eps, built from the same marginal, matches R's logLik at the reported parameters (abs diff 1.6e-13). L-BFGS restarted from that point (35 iterations) moves trait-3 τ from 11.89 to 79105.7. The logLik changes by 1.4e-5. Trait 3's spatial scale `exp(-2 log τ)` is 0.00707, next to σ² ≈ 0.170, so τ₃ sits on the boundary where the spatial variance goes to zero. κ, τ₁, τ₂, and σ_eps at that restart stay inside the comparator. τ₃ does not. Raw loadings are not compared.

## Rose verdict: PASS WITH NOTES

Notes: row stays **PARTIAL**. No tolerance, default, export, or guard was edited. No capability promotion. The from-scratch SPDE fit and τ₃ are recorded as DECISIONS on the PR, not as weaker assertions.
