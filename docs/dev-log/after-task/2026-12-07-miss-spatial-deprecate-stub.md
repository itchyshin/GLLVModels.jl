# After-task — miss_spatial deprecation and experimental markers (2026-12-07)

Shinichi accepted the Code Reviewer recommendations on 7 Dec 2026. Draft #1674
(`cursor/parity-1205-miss-spatial-adf6`) now owns `spatial_indep` and deprecates
the `fit_spatial_dep_gllvm` stub in favour of `spatial_dep`.

## What changed

- `spatial_indep` was already defined, exported, and documented on this branch.
  Its docstring, and those of `spatial_latent`, `spatial_scalar`, `spatial_dep`,
  and `SPDEIndepFit`, now open with `!!! warning "Experimental"`.
- `fit_spatial_dep_gllvm(Y)` and `fit_spatial_dep_gllvm(Y, coords)` call
  `Base.depwarn` with a message that names `spatial_dep(Y, nodes, tris, locs)`,
  then throw the same `ArgumentError` as before (including the coords-row check).
- `fit_spde_latent_gllvm`'s default `family = Poisson()` is unchanged.
  `spatial_dep` still forwards `kwargs` and does not set `family`.
- `unique = true` is still refused. No tolerance, guard, or pin changed.

## Tests

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4 julia --project=. --startup-file=no --depwarn=yes`
including `test/test_miss_spatial.jl`, `test/test_spde_latent.jl`,
`test/test_spatial_dep.jl`, and `test/test_spde_fit.jl`: **244 passed, 0 failed,
0 errored**, 24.9s. Julia 1.10.14. Full `Pkg.test` was not run. JET, Allocs,
and Aqua were not run.

## Row scope

Gaussian spatial pins on this branch (`spatial_latent`, `spatial_indep`,
`spatial_scalar`, `spatial_dep`, including the identified draw and the pinned
Poisson `spatial_dep`) are a MATCH against the stored gllvmTMB fixtures.
Refusals (`unique = true`, `rho != 1`, augmented LHS) and standard errors are
separate later rows. `unique = true` stays refused.

## Not done

`AGENTS.md` was not edited. The 2026-09-14 spatial × dep Identity still
describes the stub as the fail-loud admission; the deprecation is the new
docstring and the `depwarn`, not a rewrite of that decision. #1673 still
carries its own `spatial_indep` marker until that lane drops it.

Rose verdict: PASS WITH NOTES — the approved deprecation, export, and
experimental markers are in, the Poisson default and the `unique = true`
refusal are unchanged, and the spatial tests plus neighbours passed. Full
suite, JET, and Aqua were not run.
