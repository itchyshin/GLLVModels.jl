# After-task: miss_VP_gr Julia pins against the R fixture (2026-12-06)

## Goal

Pin Julia fits to the response tables Antigravity stored on `233df932c` in `test/fixtures/parity_miss_VP_gr/parity_miss_VP_gr.toml`, under the scorecard comparator `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`. Leave quantities that miss the comparator, or that the fixture does not store, unasserted.

## What landed

Test-only. No `src/` change. `VP(::TwoLevelFit)` and the `phylo_latent` / `phylo_indep` exports are unchanged. Existing logLik, `coef_latent`, colnames, and shares pins are unchanged.

`test/auto/test_parity_miss_VP_gr.jl` now fits the saved responses and asserts:

- `fit_phylo_latent_gllvm` logLik and fixed-effect coefficients against `phylo_latent_twin`
- `fit_kernel_indep_gllvm(..., common = true)` logLik against `gr_twin`, on the same responses and `Cphy`
- `fit_gaussian_sources` (trait intercepts, rank-1 latent on `unit` with `unique = false`, indep on each `unit_observation`, free residual SD) logLik against `vp_twolevel`, plus the `rr_B` share and the sum of the `diag_W` and `residual` shares

## Evidence

Julia 1.10.14. `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `JULIA_NUM_THREADS=4`.

| Quantity | Julia | R | abs diff |
| --- | --- | --- | --- |
| phylo logLik | -18.213156171192274 | -18.21315617124054 | 4.83e-11 |
| phylo coef, max | | | 2.10e-6 |
| gr logLik | -19.86300525755498 | -19.86300525917278 | 1.62e-9 |
| VP logLik | -40.5744023669094 | -40.57440236866675 | 1.76e-9 |
| `rr_B` shares, max | | | 6.47e-6 |

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4 julia --project=. --startup-file=no test/auto/test_parity_miss_VP_gr.jl` → **35 passed, 0 failed** (was 29/29 at `233df932c`).

Neighbors, same thread caps: `test/test_kernel_indep.jl` 10/10, `test/test_gaussian_sources.jl` 46/46, `test/test_spde_fit.jl` 7/7. `test/test_twolevel.jl` in a temp env with StableRNGs and ForwardDiff → 134/134. Full `Pkg.test()` was not run.

## Not asserted

- Phylogenetic loadings and shared residual variance. The fixture stores fixed-effect `coef_latent` only.
- Separate `diag_W` and `residual` columns. Both add an observation-level diagonal, so only their sum is identified. `fit_twolevel_gaussian` logLik was -39.585277075526704 against R -40.57440236866675; that fitter estimates `diag_B` and `rr_W` and has no separate residual.
- `spde_pair`. Sum of three `fit_spde_gaussian` fits on `spde_mesh_delaunay` of the saved sites, and on `spde_mesh_grid((0, 1), (0, 1); nx = 4, ny = 4)`, was -40.50256039039513. R `loglik_spde` and `loglik_spatial_indep` are both -41.0467317678451. The fixture stores no mesh and no SPDE parameters.

## Rose verdict: PASS WITH NOTES

Notes: row stays partial. No tolerance, default, export, or guard was edited. No capability promotion. SPDE logLik and the unidentified within-level split are recorded as DECISIONS on the PR, not as weaker assertions.
