# After-task: miss_spatial indep, scalar, and dep (2026-12-06)

## Claim

`spatial_indep`, `spatial_scalar`, and `spatial_dep` are Julia names for the three remaining gllvmTMB spatial formula terms, on machinery that was already in the package.

- `spatial_indep` sums `spde_gaussian_marginal_loglik` across traits: shared `κ`, shared `σ²`, separate `τ` unless `common = true`.
- `spatial_scalar` is that fit with the scales tied. R's `spatial_indep(..., common = TRUE)` is the same model; the stored R fits match each other, and the two Julia calls match each other.
- `spatial_dep` calls `fit_spde_latent_gllvm` with `K` equal to the number of traits. `fit_spatial_dep_gllvm` is still the Arc 0 stub that throws.

Gaussian only for the independent-field terms. There is no Laplace in this package for per-trait SPDE fields.

## What landed

- `src/spatial_modes.jl`, exported next to `spatial_latent`.
- Fixtures from `generate_miss_spatial_modes.R` on the seed-1205 mesh and response already used for `spatial_latent`. No gllvmTMB source is copied.
- `test/test_miss_spatial.jl` asserts only quantities that meet the scorecard comparator.
- Docstring, `docs/src/api.md`, and a short tutorial paragraph.

## Tests

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4
julia --project=. --startup-file=no
```

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4
julia --project=. --startup-file=no
```

That process included `test/test_miss_spatial.jl`, `test/test_spde_latent.jl`, `test/test_spatial_dep.jl`, and `test/test_spde_fit.jl`. Result: 139 passed, 0 failed, 0 errored. Of those, the new sets are formula terms 20, `spatial_indep` 13, `spatial_scalar` 22, and `spatial_dep` 24. Neighbors: `spatial_latent` 20 + 15, SPDE latent 12, spatial-dep admission 6, SPDE Gaussian fit 7. Full `Pkg.test` was not run.

## R parity

R 4.3.3, gllvmTMB 0.9.1, git `79f276a56ed3c2c48fadc38c96e6e0feb514a668`, TMB 1.9.25, fmesher 0.8.0. `TMB::openmp(1)`. Seed 1205. Gaussian convergence 0 on all four fits (`spatial_indep`, `spatial_scalar`, `spatial_indep(common = TRUE)`, `spatial_dep`).

Comparator `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`.

Pinned, with the largest relative gap on that set:

| model | pinned | largest rel on the pinned set |
| --- | --- | --- |
| `spatial_indep` | loglik, κ, σ², σ_eps, β, τ₁, τ₂ | τ₂, about 6.2e-5 |
| `spatial_scalar` and `spatial_indep(common = true)` | loglik, σ², σ_eps, β | loglik, about 9e-11 |
| `spatial_dep` | loglik, κ, σ², σ_eps, β, sign-aligned `Λ/τ` except `λ₃₃`, and the Gram matrix `ΛΛ'/τ²` | `λ₃₁`, about 1.3e-6 |

Not pinned, and not asserted:

| quantity | abs | rel | why |
| --- | --- | --- | --- |
| indep τ₃ | 1584 | 0.993 | Julia τ ≈ 1596, R τ ≈ 11.63. Trait 3's spatial variance is negligible beside the nugget. loglik still meets the comparator (rel 2.7e-7), and Julia's loglik is slightly higher. |
| scalar κ | 3.67 | 0.031 | Julia κ ≈ 118, R κ ≈ 115. The tied-scale range is shorter than the mesh spacing, so κ and τ trade off. |
| scalar τ | 11.35 | 0.636 | Julia τ ≈ 17.86, R τ ≈ 6.51. Same ridge. loglik rel ≈ 8.8e-11. |
| dep λ₃₃ | 4.19e-5 | 0.909 | Both diagonals are about 1e-5 (a near-null third factor; the draw is rank 1). Gram entry (3, 3) meets the comparator (rel 1.1e-6). |

A Poisson `spatial_dep` trial (seed 1206, same mesh, `gllvmTMBcontrol(se = FALSE)`) returned convergence 1. Those estimates are not stored and not pinned. Poisson `spatial_indep` / `spatial_scalar` are not implemented.

## Not in this slice

`unique = true`, `rho != 1`, augmented `1 + x | coords`, the pre-0.1.4 orientation (refused, including for `spatial_scalar`, which R still accepts with a warning), `@formula` wiring, standard errors, and a `τ = 1` reparameterization of the latent engine.

## Rose verdict

Rose verdict: PASS WITH NOTES — Gaussian `spatial_indep`, `spatial_scalar`, and `spatial_dep` are pinned on the quantities that meet the comparator. The flat `τ` / `κ` directions and the near-null Cholesky diagonal are reported and not asserted. Poisson is not pinned. `fit_spatial_dep_gllvm` is unchanged.
