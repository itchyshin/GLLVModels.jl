# After-task: miss_spatial first slice (2026-12-06)

## Claim

`spatial_latent` is the Julia name of gllvmTMB's `spatial_latent(0 + trait | coords, d = K)`. It calls the existing `fit_spde_latent_gllvm` with `K = d`. This slice fits that low-rank term only.

## What landed

- `src/spatial_latent.jl`: exported wrapper plus a quoted-term parser. `unique = true`, `rho != 1`, an augmented LHS, the pre-0.1.4 `coords | trait` orientation, and `d > p` throw `ArgumentError`.
- The estimator is unchanged. R fixes the shared field scale at 1 and stores it in `Λ`. Julia still estimates `τ` (issue #1228). The pin compares sign-aligned `Λ / τ` with R's `Lambda_spde`.
- Fixture `test/parity/fixtures/miss_spatial/`: R generator, mesh, response, and `r_estimates.csv`. No gllvmTMB source is copied.
- `test/test_miss_spatial.jl` asserts the scorecard comparator on the quantities that meet it.
- Docstring, `docs/src/api.md`, and a short tutorial paragraph.

## Tests

The new tests compare a live fit to the R fixture (independent calculation) and throw on malformed terms.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4
julia --project=. --startup-file=no
  include test/test_miss_spatial.jl
  include test/test_spde_latent.jl
```

Julia 1.10.14.

| Testset | Result |
| --- | --- |
| spatial_latent formula term | 20 passed, 0 failed |
| miss_spatial Gaussian spatial_latent vs gllvmTMB | 15 passed, 0 failed |
| SPDE latent GLLVModels (neighbor) | 12 passed, 0 failed |

Total 47 passed, 0 failed, 0 errored. Full `Pkg.test`, JET, Aqua, and Allocs were not run. There is no `API_STABLE` / `API_EXPERIMENTAL` list or test in this repo.

## R parity

R 4.3.3, gllvmTMB 0.9.1, git `79f276a56ed3c2c48fadc38c96e6e0feb514a668`, TMB 1.9.25, fmesher 0.8.0. `TMB::openmp(1)`. Seed 1205. Convergence 0.

Comparator `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`.

| quantity | abs | rel |
| --- | --- | --- |
| loglik | 2.790e-11 | 6.642e-13 |
| kappa | 1.336e-5 | 1.340e-6 |
| sigma2 | 6.204e-9 | 3.509e-8 |
| sigma_eps | 7.377e-9 | 1.754e-8 |
| beta_1 | 5.462e-7 | 1.765e-6 |
| beta_2 | 1.092e-7 | 2.700e-7 |
| beta_3 | 2.156e-7 | 4.458e-7 |
| lambda_1_1 (sign-aligned Λ/τ) | 7.028e-5 | 2.141e-6 |
| lambda_2_1 | 2.751e-5 | 1.247e-6 |
| lambda_3_1 | 2.697e-5 | 5.267e-6 |

Gaussian Laplace is the exact marginal, so the log-likelihoods are the same integration rule. Standard errors were not requested on the R fit (`se = FALSE`) and are not pinned. Raw `Λ` and `τ` are not pinned; only the identified ratio is.

## Not in this slice

`spatial_indep`, `spatial_dep`, `spatial_scalar`, `unique = true`, `rho != 1`, augmented `1 + x | coords`, `@formula` wiring, and a `τ = 1` reparameterization.

## Rose verdict

Rose verdict: PASS WITH NOTES — Gaussian `spatial_latent` d = 1 meets the comparator on the shared mesh; the rest of scorecard row `miss_spatial` is still absent.
