# After-task: miss_spatial wide indep and Poisson dep (2026-12-06)

## Claim

Two more quantities on scorecard row `miss_spatial` meet the existing comparator against gllvmTMB 0.9.1, on fitters that were already in the package.

- Wide Gaussian data, one row per site, `traits(t1, t2, t3) ~ 1 + spatial_indep(1 | coords)`, with the mesh built on the stacked rows, reproduces the long-format `spatial_indep` estimates. Julia's existing `spatial_indep(0 + trait | coords)` matches that file on the same quantities the long pin already asserts.
- Poisson `spatial_dep(0 + trait | coords)` on a 4×4 lattice (`p = 2`, seed 7, nlminb convergence 0) matches `spatial_dep` with `family = Poisson()`, which calls `fit_spde_latent_gllvm` at `K = p`. Identified loadings are sign-aligned `Λ/τ`.

No `src/` change. `spatial_indep` still refuses `unique = true`. Augmented `1 + x | coords` is still refused.

## What landed

- `test/parity/fixtures/miss_spatial/generate_miss_spatial_followup.R` and the numeric files it writes. No gllvmTMB source is copied.
- `test/test_miss_spatial.jl` asserts the wide Gaussian set (still skipping `τ₃`) and the Poisson set (loglik, `κ`, intercepts, both loading columns, Gram). It also locks the `unique = true` refusal.

## Tests

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4
julia --project=. --startup-file=no
```

That process included `test/test_miss_spatial.jl`, `test/test_spde_latent.jl`, `test/test_spatial_dep.jl`, and `test/test_spde_fit.jl`. Result: 178 passed, 0 failed, 0 errored, 24.1s. Julia 1.10.10. Full `Pkg.test`, JET, and Aqua were not run. No docstring or tutorial change: the public calls are unchanged.

## R parity

R 4.3.3, gllvmTMB 0.9.1, git `79f276a56ed3c2c48fadc38c96e6e0feb514a668`, TMB 1.9.25, fmesher 0.8.0. `TMB::openmp(1)`. `gllvmTMBcontrol(se = FALSE)`.

Comparator `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`.

Wide R estimates equal the long `r_estimates_indep.csv` on every stored quantity (absolute difference 0). Largest relative gap of Julia against that file, on the asserted set, is `κ` at 3.444e-5.

Poisson, seed 7: loglik relative gap 8.27e-13. Largest relative gap on the asserted set is `λ₂₂` at 6.558e-6. R stores `sigma_eps = 1` and Julia's Poisson dispersion is `NaN`; that slot is not an estimated parameter and is not compared.

Poisson nlminb codes, all 0, none needing a raised iteration cap: `(m, p, seed)` = `(4, 2, 7)`, `(4, 2, 11)`, `(5, 2, 21)`, `(4, 3, 1207)`, `(6, 2, 3)`. The earlier seed-1206 trial that stopped at code 1 was not regenerated.

## Not pinned

- `spatial_indep(..., unique = TRUE)`, long and wide: R's `match.call` reports an unused argument. Julia throws `ArgumentError`. There is no numeric target.
- `spatial_indep(1 + x | coords)`: R nlminb convergence 1, loglik −46.4757. Julia still throws on an augmented LHS.
- `spatial_latent(1 + x | coords, d = 1)`: R convergence 0, loglik −41.32527, six loadings. Julia has no slope likelihood.
- `spatial_latent(..., unique = TRUE)`: R convergence 0, loglik −41.99649, with `τ₁ ≈ 1.06e7`. That is the loadings-plus-diagonal model, which this slice refuses.

## Rose verdict

PASS WITH NOTES — pins stay inside the comparator and add no `src/` change. The row stays partial. Full `Pkg.test` was not run. Scorecard files were not edited.
