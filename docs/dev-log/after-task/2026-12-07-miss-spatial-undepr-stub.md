# After Task: drop the fit_spatial_dep_gllvm deprecation

## Goal

Take the `Base.depwarn` off `fit_spatial_dep_gllvm` on draft #1674. The 7 Dec approval did not include that deprecation. Keep `spatial_indep`, the Poisson default, and the experimental markers.

## Implemented

`src/spatial_dep.jl` is again the `origin/main` file: both arities throw the same `ArgumentError` and do not warn. Docstring, tutorial, and test lines that existed only to describe the deprecation are gone. `spatial_indep` stays exported. The five experimental admonitions stay. The test that read `spde_latent.jl` for the string `family = Poisson()` now calls `spatial_dep` with no `family` keyword and checks `fit.family == Poisson()`.

## Mathematical Contract

Unchanged. `spatial_dep` still calls `fit_spde_latent_gllvm` at `K` equal to the number of traits. `fit_spatial_dep_gllvm` is still the Arc 0 stub from the 2026-09-14 identity note.

## Files Changed

- `src/spatial_dep.jl` — restored to `origin/main`.
- `src/spatial_modes.jl` — deprecation sentences removed; experimental admonitions kept.
- `src/GLLVModels.jl` — include comment restored.
- `test/test_spatial_dep.jl` — deprecation testset removed; Poisson default is a fit.
- `docs/src/tutorial.md` — deprecation sentence removed.
- `docs/dev-log/check-log.md` — this run.
- `docs/dev-log/after-task/2026-12-07-miss-spatial-undepr-stub.md` — this report.

## Tests Added

One behaviour check in `test/test_spatial_dep.jl`: `spatial_dep` with no `family` returns `family == Poisson()`. It satisfies the behaviour clause (the fitted object, not a source grep). The deprecation testset was removed because the warning was removed.

## Benchmark Numbers

N/A — no hot-path change. The stub throws before any likelihood, and `spatial_dep` still forwards to the existing fitter.

## R-Parity Verdict

Parity: N/A — this commit does not change a likelihood, a pin, or a tolerance. The existing `miss_spatial` pins were re-run and still pass inside the 237.

## JET / Allocs / Aqua Verdicts

- JET: not run — no new numeric path.
- Allocs: not run — no hot path.
- Aqua: not run — no export or Project.toml change.

## Checks Run

```
python3 tools/check_reader_surface.py --landing-contract
```

`LANDING_CONTRACT_PASS`. `READER_SURFACE_PASS source_files=23`.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4 \
  julia --project=. --startup-file=no
```

One process included `test/test_miss_spatial.jl`, `test/test_spde_latent.jl`, `test/test_spatial_dep.jl`, and `test/test_spde_fit.jl`. Julia 1.10.14. 237 passed, 0 failed, 0 errored, 24.8s. The previous head was 244; the 7 removed checks were the deprecation warning. Full `Pkg.test` was not run.

## Consistency Audit

`rg` for `fit_spatial_dep_gllvm is deprecated` and `_FIT_SPATIAL_DEP_GLLVM_DEPRECATION` under `src/`, `test/`, and `docs/src`: no matches. `git diff origin/main -- src/spatial_dep.jl` is empty. README, CLAUDE.md, and `docs/PERF-plus-design.md` were not edited. The earlier after-task `2026-12-07-miss-spatial-deprecate-stub.md` is left as the record of the commit it describes.

## GitHub Issue Maintenance

No issue opened or closed. The note goes on existing PR #1674.

## What Did Not Go Smoothly

The VM had no Julia install. Julia 1.10.14 was installed with juliaup, and `Pkg.instantiate` wrote a gitignored local `Manifest.toml`. Tracked `Project.toml` did not change.

## Team Learning

A deprecation is an API change. It stays out unless the approval card names it.

## Remaining Risks

- Full `Pkg.test`, JET, and Aqua were not run.
- `fit_spatial_dep_gllvm` is still a throwing stub. `spatial_dep` is the working name. That split was already the branch before this commit.

## Known Limitations

`unique = true`, `rho != 1`, and an augmented left-hand side stay refused. Standard errors are not pinned. This commit does not add them.

## Next Command

none — the four local test files and the restored stub are the checks this reversal needed.

## Rose Verdict

Rose verdict: PASS WITH NOTES — deprecation removed and `spatial_dep.jl` matches `origin/main`; full suite, JET, and Aqua were not run.
