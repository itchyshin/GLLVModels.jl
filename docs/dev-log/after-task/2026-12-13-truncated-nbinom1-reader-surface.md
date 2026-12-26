# After Task: truncated NB1 reader surface

## Goal

Make the Documenter job on PR #1664 pass its strict docs build and reader-surface checks, without touching `CERTIFIED_CELLS`.

## Implemented

`fit_truncated_nbinom1_gllvm`'s public docstring no longer points at an internal dev-log. The same sentence still says this slice has no Laplace breakdown guard and no per-trait φ, and that `converged` requires Optim's verdict and the gradient test. No likelihood, packing, or export changed. `docs/make.jl` still has `warnonly = false`.

## Mathematical Contract

Unchanged. Zero-truncated NB1, log link on the untruncated mean, shared φ. No new equation.

## Files Changed

- `src/families/truncated_nbinom1.jl` — public fitter docstring wording
- `docs/dev-log/check-log.d/2026-12-13-truncated-nbinom1-reader-surface.md`
- `docs/dev-log/after-task/2026-12-13-truncated-nbinom1-reader-surface.md`

## Tests Added

None. The failing check is the existing reader-surface scanner, not a new test.

## Benchmark Numbers

N/A — no hot-path change. One docstring sentence was reworded.

## R-Parity Verdict

Parity: N/A — change does not touch the parity surface.

## JET / Allocs / Aqua Verdicts

- JET: not run — docstring wording only
- Allocs: not run — docstring wording only
- Aqua: not run — docstring wording only

## Checks Run

Julia 1.10.14.

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GLLVM_DOCS_DEPLOY=false julia --project=docs docs/make.jl` exited 0. Documenter ran Doctest, ExpandTemplates, CrossReferences, CheckDocument, and the VitePress render (`docs/build/1`, 37 HTML pages).

`python3 tools/check_reader_surface.py --landing-contract` exited 0: `LANDING_CONTRACT_PASS`, `READER_SURFACE_PASS source_files=23`.

`python3 tools/check_reader_surface.py --rendered docs/build/1` exited 0: `READER_SURFACE_PASS rendered_pages=37`.

## Consistency Audit

The rendered-page scanner is the stale-wording check for this change: it rejects `\b(?:lane|worktree|dev-log)\b` in visible HTML, including expanded docstrings. It reported one finding before the edit (CI job 147110838013) and zero after. README, CLAUDE.md, and `docs/src/` were not edited. `docs/make.jl` `warnonly` stays `false`.

## GitHub Issue Maintenance

No issue action. PR #1664 title and body stay as they are. The shard 8/8 failure is held under PENDING-DECISION Q-T2 and was not part of this change.

## What Did Not Go Smoothly

The Documenter *build* on CI already exited successfully. The job failed one step later, on the rendered reader-surface check, because the docstring used an internal path name.

## Team Learning

Public docstrings that Documenter expands into the API page are reader surface, so internal path names belong in `#` comments, not in those docstrings.

## Remaining Risks

- CI shard 8/8 (`CERTIFIED_CELLS` in `test/test_curvature_census.jl`) is still failing and was left untouched, under PENDING-DECISION Q-T2.
- Full `Pkg.test()` was not run. The edit is a docstring sentence.

## Known Limitations

The truncated NB1 fitter is still the first slice: shared φ, no Laplace breakdown guard, no per-trait φ. That limit is still stated on the reader surface.

## Next Command

None for this docs check. The curvature-census shard stays a separate decision.

## Rose Verdict

Rose verdict: PASS WITH NOTES — reader-surface and strict Documenter build pass locally; the held shard 8/8 curvature failure and the unrun full suite are unchanged and out of this slice.
