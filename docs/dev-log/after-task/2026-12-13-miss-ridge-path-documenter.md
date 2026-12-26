# After Task: Documenter manual for ridge_path

## Goal

Include the `ridge_path` docstrings in the Documenter manual so the strict docs build succeeds (refs #1649).

## Implemented

`makedocs` failed with `[:missing_docs]` for `ridge_path`, `GllvmRidgePath`, and `_max_loading_by_trait`. The public pair is now in an `@docs` block on the API reference page. The internal helper is in an `@docs` block on the low-level reference page. `warnonly` stays `false`. No source, test, or workflow files changed.

## Mathematical Contract

No likelihood or parameterisation change. The documented routine is the existing Gaussian loading-ridge sweep.

## Files Changed

- `docs/src/api.md` — `@docs` for `ridge_path` and `GllvmRidgePath`.
- `docs/src/low-level-reference.md` — `@docs` for `GLLVModels._max_loading_by_trait`.
- `docs/dev-log/check-log.md` — this check.
- `docs/dev-log/after-task/2026-12-13-miss-ridge-path-documenter.md` — this report.

## Tests Added

None. The failing check is the Documenter build, not a `Test.jl` case. No new test file.

## Benchmark Numbers

N/A — no hot-path change. Documentation pages only.

## R-Parity Verdict

Parity: N/A — change does not touch the parity surface.

## JET / Allocs / Aqua Verdicts

- JET: not run — no `src/` change.
- Allocs: not run — no hot path.
- Aqua: not run — no `Project.toml`, export, or dependency change.

## Checks Run

- `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GLLVM_DOCS_DEPLOY=false julia --project=docs docs/make.jl` (Julia 1.10.14): exit 0. Documenter reported CheckDocument then RenderDocument. Deployment was skipped, as requested by `GLLVM_DOCS_DEPLOY=false`.
- `python3 tools/check_reader_surface.py --landing-contract`: `LANDING_CONTRACT_PASS`; `READER_SURFACE_PASS source_files=23`.
- `python3 tools/check_reader_surface.py --rendered docs/build/1`: `READER_SURFACE_PASS rendered_pages=37`.

## Consistency Audit

`rg "Gaussian only|not yet implemented|planned next|TODO|FIXME" docs/src/api.md docs/src/low-level-reference.md` returned no matches. The new API paragraph states the finite-`tau` limit as the intercept-only Gaussian route only.

## GitHub Issue Maintenance

No issue action. The open pull request already tracks this branch. Its title and body were left unchanged.

## What Did Not Go Smoothly

The CI log already named the three missing docstrings. The local build confirms they are included. VitePress printed a chunk-size warning and DocumenterVitepress substituted a default `package.json`; neither failed the build.

## Team Learning

New exported docstrings need an `@docs` entry on a page Documenter expands before the strict docs job is expected to pass.

## Remaining Risks

- Full `Pkg.test()`, JET, and Aqua were not re-run. This change does not edit `src/` or `test/`.
- `ridge_path` remains the Gaussian intercept-only route described in its docstring.

## Known Limitations

The manual entry does not add a formula front end, a non-Gaussian ridge path, or a printed verdict table.

## Next Command

none — documentation check for this slice is closed.

## Rose Verdict

Rose verdict: PASS WITH NOTES — docs strictness unchanged and both reader-surface checks passed; package quality tools were not re-run because no source changed.
