# After-task: miss_spatial identified-draw pins (2026-12-07)

## Claim

The four quantities that the seed-1205 fixtures left unasserted now meet the scorecard comparator against gllvmTMB 0.9.1, on a second draw where they are identified: `spatial_indep` `τ₃`, `spatial_scalar` `κ` and `τ`, and `spatial_dep` `λ₃₃`. The seed-1205 pins and their "not asserted" comments are unchanged; those directions are still flat on that draw.

No `src/` change. `fit_spatial_dep_gllvm` is still the Arc 0 stub that throws.

## What landed

- `test/parity/fixtures/miss_spatial/generate_miss_spatial_ident.R` and the files it writes (`*_ident.csv`, `PROVENANCE_ident`). No gllvmTMB source is copied.
- Three testsets at the end of `test/test_miss_spatial.jl`: identified `spatial_indep`, `spatial_scalar`, and `spatial_dep`.

The draw is a 6×6 lattice on `[0, 1]²`, `p = 3`, seed 20261207. Three smooth fields (`sin(πx) + 0.5cos(πy)`, `cos(πx)sin(πy)`, `x − y`, each centred and scaled) are mixed by a full-rank lower-triangular loading, with `σ_eps = 0.25`. Every trait has spatial variance, the third factor is not null, and the fitted range (about 1.1 for the tied-scale fit) is well above the 0.2 lattice spacing. This was the first draw tried; no seed search.

## Tests

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4
julia --project=. --startup-file=no
```

One process included `test/test_miss_spatial.jl`, `test/test_spde_latent.jl`, `test/test_spatial_dep.jl`, and `test/test_spde_fit.jl`: 225 passed, 0 failed, 0 errored, 31.1s (178 before this slice, 47 new). Julia 1.10.14. Full `Pkg.test`, JET, and Aqua were not run.

## R parity

R 4.3.3, gllvmTMB 0.9.1, git `79f276a56ed3c2c48fadc38c96e6e0feb514a668` (current `main`), TMB 1.9.25, fmesher 0.8.0, `TMB::openmp(1)`, `gllvmTMBcontrol(se = FALSE)`. nlminb convergence 0 for all three fits; R max absolute gradient 1.7e-5 to 2.1e-5.

Comparator `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`. Same Gaussian marginal on both sides.

| quantity | Julia | R | rel |
| --- | --- | --- | --- |
| indep `τ₃` | 0.2000857 | 0.2000856 | 3.24e-7 |
| scalar `κ` | 2.584443 | 2.584445 | 4.41e-7 |
| scalar `τ` | 0.1521471 | 0.1521471 | 9.44e-8 |
| dep `λ₃₃` (sign-aligned `Λ/τ`) | −3.029696 | −3.029683 | 4.34e-6 |

Largest relative gap per model on the full asserted set: indep `β₁` 1.91e-5; scalar `β₂` 6.12e-6; dep `β₁` 2.77e-5. Log-likelihood relative gaps: 3.0e-13, 6.2e-14, 2.9e-12.

## Not done

- `fit_spatial_dep_gllvm` stays the stub. Its arities are `(Y)` and `(Y, coords)` with one coordinate row per trait and no mesh, so a wrapper over `fit_spde_latent_gllvm` needs a new `(Y, nodes, tris, locs)` arity. That is an API choice, and `test/test_spatial_dep.jl` requires the stub to throw. Left as a DECISIONS proposal.
- `unique`, `rho != 1`, augmented `1 + x | coords`, standard errors, and Poisson `spatial_indep` / `spatial_scalar` are unchanged from the previous slices.

## Rose verdict

PASS WITH NOTES — new pins only, inside the comparator; existing pins and tolerances untouched; no `src/` change. The row stays partial for the reasons under "Not done". Full `Pkg.test` was not run.
