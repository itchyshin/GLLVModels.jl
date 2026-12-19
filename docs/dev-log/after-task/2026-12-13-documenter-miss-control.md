# After Task: Documenter missing docs for miss_control

## Goal

Make the Documenter build and the reader-surface checks pass on `cursor/parity-1205-miss-miss-control-f838` without weakening `warnonly = false`.

## Implemented

`makedocs` stopped with `[:missing_docs]` before rendering. Four docstrings were absent from every `@docs` block: `MissControl`, `ImputeModel`, `_check_mi_front_end`, and `_standardize_impute`. The two types are now listed next to `miss_control` and `impute_model` in `docs/src/api.md`, qualified as `GLLVModels.MissControl` and `GLLVModels.ImputeModel` because they are not exported. The two underscore helpers are ordinary `#` comments, with the same wording kept and the Documenter links removed. That matches the 2026-09-03 treatment of docstringed internals. The likelihood, exports, and `miss_control` / `impute_model` behaviour are unchanged. `.github/` was not edited. `docs/make.jl` still has `warnonly = false`.

## Mathematical Contract

N/A. No likelihood, packing, or parameterisation change.

## Files Changed

- `src/miss_control.jl` — `_standardize_impute` and `_check_mi_front_end` comments.
- `docs/src/api.md` — `@docs` entries for `GLLVModels.MissControl` and `GLLVModels.ImputeModel`.
- `docs/dev-log/check-log.md` — this run's command tally.
- `AGENTS.md` — phase-state snapshot line.

## Tests Added

None. The failing check is Documenter's `checkdocs`, which the docs build exercises. No new `test/` file: the numerical bodies of the two helpers are unchanged, and no existing test reads those docstrings.

## Benchmark Numbers

N/A — no hot-path change. The edit is docstring placement.

## R-Parity Verdict

Parity: N/A — change does not touch the parity surface.

## JET / Allocs / Aqua Verdicts

- JET: not run — no numerical or type-signature change.
- Allocs: not run — no hot-path change.
- Aqua: not run — exports and `Project.toml` are unchanged.

## Docs / Examples

`MissControl` and `ImputeModel` render on the API reference page. The constructor examples already in those docstrings are unchanged. README, tutorials, and `Project.toml` version stay `0.3.0`.

## Verification

Julia 1.13.5. `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GLLVM_DOCS_DEPLOY=false`.

- `julia --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'` then `julia --project=docs docs/make.jl`: exit 0. The local `[sources]` path that `Pkg.develop` wrote into `docs/Project.toml` was reverted and is not committed.
- `python3 tools/check_reader_surface.py --landing-contract`: `LANDING_CONTRACT_PASS`, `READER_SURFACE_PASS source_files=23`.
- `python3 tools/check_reader_surface.py --rendered docs/build/1`: `READER_SURFACE_PASS rendered_pages=37`, 0 findings.

## Stale-wording scan

Not a capability-claim edit. Scanned the new API lines and the two type docstrings for reader-surface rules (issue numbers, pull-request numbers, `lane` / `worktree` / `dev-log`, agent-audit language, capability-ledger / scoreboard / parity-fixture wording). The rendered check covers the generated pages, including those docstrings, and reported 0 findings.

## Remaining risks

The GitHub Documenter job on this push is the confirmation that CI's Julia 1 image agrees with this local 1.13.5 build. Full `Pkg.test`, Aqua, and JET were not re-run.

## Rose audit verdict

Rose verdict: PASS WITH NOTES — Documenter strictness is unchanged and both reader-surface checks are clean; the package suite was not re-run because the numerical path is unchanged.
