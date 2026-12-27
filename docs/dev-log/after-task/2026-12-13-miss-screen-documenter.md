# After Task: Documenter build for the miss_screen page

## Goal

Make `docs/make.jl` and the reader-surface checks pass on PR #1676 without
weakening Documenter strictness.

## Implemented

`docs/src/diagnostics.md` now lists the three docstrings Documenter rejected.
`ScreenControl`, `screen_gllvmTMB`, and `GllvmTMBScreen` are unexported, so
the manual names them as `GLLVModels.ScreenControl`,
`GLLVModels.screen_gllvmTMB`, and `GLLVModels.GllvmTMBScreen`. The bare name
`screen_gllvmTMB` was an undefined binding in the `@docs` block. No source,
export, or likelihood change.

## Mathematical Contract

N/A. Documentation page only. The binomial screen likelihood is unchanged.

## Files Changed

- `docs/src/diagnostics.md` — qualified `@docs` entries for the three missing bindings.
- `docs/dev-log/check-log.md` — this run's Documenter and reader-surface results.
- `docs/dev-log/after-task/2026-12-13-miss-screen-documenter.md` — this report.
- `AGENTS.md` — phase-snapshot line for the docs repair.

## Tests Added

None. The failure was a docs-page binding, not a new behaviour. The existing
screen tests were not re-run.

## Benchmark Numbers

Benchmarks: N/A — no hot-path change.

## R-Parity Verdict

Parity: N/A — change does not touch the parity surface.

## JET / Allocs / Aqua Verdicts

- JET: not run — no `src/` change.
- Allocs: not run — no hot-path change.
- Aqua: not run — no export, dependency, or `Project.toml` change.

## Docs / examples synchronized

The diagnostics manual now includes the same three docstrings the module
already carried. Landing contract and the rendered site were checked after
the build.

## What went wrong or felt clumsy

The alias was written into `@docs` as `screen_gllvmTMB`. Documenter only
resolves a bare name when that name is exported, so the line was an undefined
binding and the docstring still counted as missing. The two result types were
documented in `src/screen.jl` and omitted from the manual entirely.

## Remaining risks

CI on the pushed commit is the confirmation that GitHub's Documenter job
matches this local exit 0. Local `Pkg.test()`, Aqua, and JET were not run.

## Next command

`gh run list --limit 3` after the push, then `gh run view` on the Documenter
workflow for this branch.

## Rose audit verdict

Rose verdict: PASS WITH NOTES — local Documenter and reader-surface checks are
clean; the GitHub Documenter job has not been observed on this commit yet, and
the package test suite was not re-run.
