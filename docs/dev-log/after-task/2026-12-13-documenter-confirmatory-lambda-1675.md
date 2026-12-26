# After Task: Documenter entries for confirmatory lambda builders

## Goal

Make the strict Documenter build on PR #1675 exit 0, without changing shard 6/8 or 7/8 test expectations.

## Implemented

`confirmatory_lambda`, `suggest_lambda_constraint`, and `suggest_lambda_constraints` already had docstrings and were already exported. They were not named in any canonical `@docs` block, so Documenter reported `missing_docs` for those three methods and `cross_references` for the four `@ref`s in `docs/src/confidence-intervals.md` ("No docstring found in doc"). The three names are now in the Inference & Confidence Intervals block of `docs/src/api.md`. `docs/make.jl` still has `warnonly = false`. No likelihood, fitter, or test file changed.

## Mathematical Contract

No likelihood or packing change. The page now publishes the existing builders: free cells are `NaN`, a finite entry is a pin, and the fitted-model default of `suggest_lambda_constraints` stays `("varimax_threshold", "wald_retention")`.

## Files Changed

- `docs/src/api.md` — the three builders in the Inference `@docs` block.
- `docs/dev-log/check-log.md` — this run.
- `docs/dev-log/after-task/2026-12-13-documenter-confirmatory-lambda-1675.md` — this report.

## Tests Added

None. The failing shard expectations in `test/auto/test_confirmatory_lambda_extend_1649.jl` and `test/auto/test_confirmatory_lambda_1649.jl` are held under PENDING-DECISION Q-T3 and were not edited.

## Benchmark Numbers

N/A — no hot-path change. The edit is a documentation index entry.

## R-Parity Verdict

Parity: N/A — change does not touch the parity surface.

## JET / Allocs / Aqua Verdicts

- JET: not run — no source change.
- Allocs: not run — no source change.
- Aqua: not run — no `Project.toml` or export-list change.

## Checks Run

Julia 1.13.5, Documenter 1.20.0, DocumenterVitepress 0.3.10.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GLLVM_DOCS_DEPLOY=false julia --project=docs docs/make.jl
```

`MAKE_EXIT:0`. The log shows `CrossReferences: building cross-references`, `CheckDocument: running document checks`, and `Populate: populating indices` with no `Error`. The rendered API page contains the three docstrings, and `confidence-intervals.html` links `confirmatory_lambda` to `/api#GLLVModels.confirmatory_lambda`.

```
python3 tools/check_reader_surface.py --landing-contract
```

`LANDING_CONTRACT_PASS` and `READER_SURFACE_PASS source_files=23`.

```
python3 tools/check_reader_surface.py --rendered docs/build/1
```

`READER_SURFACE_PASS rendered_pages=37`.

## Consistency Audit

The CI failure (run 47936624908) named exactly those three docstrings and the four `@ref`s in `docs/src/confidence-intervals.md`. After the build, those `@ref`s resolve into the API page. No README, CLAUDE.md, or capability-status wording was changed. `rg "confirmatory_lambda|suggest_lambda_constraint" docs/src` shows the prose page and the new `@docs` names.

## GitHub Issue Maintenance

No issue action. PR #1675 stays open. Its title and body are unchanged. Shard 6/8 and 7/8 remain the separate Q-T3 decision.

## What Did Not Go Smoothly

This machine had no Julia. A fresh juliaup install (1.13.5, the current `release` channel, matching Documenter CI's `version: '1'`) plus `Pkg.develop` of the local package was required before `docs/make.jl`. That develop step wrote a local `[sources]` path into `docs/Project.toml`; that edit was reverted and is not part of the commit. The first cold instantiate and build is what the exit code above records.

## Team Learning

A new public docstring has to be named in a canonical `@docs` block in the same change that the prose page `@ref`s it, because `warnonly = false` treats both omissions as build errors.

## Remaining Risks

- Shard 6/8 and 7/8 of the Julia CI matrix are still failing. This commit does not touch those tests.
- Full `Pkg.test()` was not run. The change is documentation only.

## Known Limitations

The builders' behaviour is unchanged. Phylogenetic `lambda_constraint` and a formula-object entry point remain out of scope, as on the existing PR.

## Next Command

None for this Documenter repair. The Q-T3 shard failures are a separate decision.

## Rose verdict

Rose verdict: PASS WITH NOTES — Documenter and both reader-surface checks pass; shard 6/8 and 7/8 stay failing under Q-T3 and were not modified.
