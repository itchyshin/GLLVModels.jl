# After Task: Documenter missing_docs for spatial parser helpers

## Goal

Clear the Documenter `:missing_docs` failure on ready PR #1674 for the two unexported spatial formula parsers.

## Implemented

`_parse_spatial_latent_term` and `_parse_spatial_mode_term` keep the same notes as ordinary `#` comments. That is this repo's convention for unexported helpers: a `"""` docstring must appear in some `@docs` block, and these parsers are not part of the public manual. The public `spatial_latent` and `spatial_dep` docstrings no longer contain `issue #1228`. The rendered reader-surface check rejects that phrase, and the Documenter job runs that check after `makedocs`. The scale statement is unchanged: Julia still estimates `τ`, and the identified loadings are `Λ / τ`.

## Mathematical Contract

No likelihood, packing, or link change. The SPDE latent marginal is the same function of `(Λ, τ)` as before this edit.

## Files Changed

- `src/spatial_latent.jl` — parser comment; public docstring wording.
- `src/spatial_modes.jl` — parser comment; public docstring wording.
- `docs/dev-log/check-log.md` — this check.
- `docs/dev-log/after-task/2026-12-13-miss-spatial-missing-docs.md` — this report.

## Tests Added

None. The failing gate is Documenter's `CheckDocument`, not a `Test.jl` assertion. Existing formula tests still call the same functions.

## Benchmark Numbers

N/A — no hot-path change. The edit does not touch a likelihood or a solver.

## R-Parity Verdict

Parity: N/A — change does not touch the parity surface.

## JET / Allocs / Aqua Verdicts

- JET: not run — no type or inference change.
- Allocs: not run — no inner-loop change.
- Aqua: not run — no export, dependency, or `Project.toml` change.

## Checks Run

Julia 1.10.14, Documenter 1.20.0, DocumenterVitepress 0.3.10.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1 GLLVM_DOCS_DEPLOY=false \
  julia --project=docs docs/make.jl
```

Exit 0. `CheckDocument` ran. The log contains no `:missing_docs` and no `:cross_references`.

```sh
python3 tools/check_reader_surface.py --landing-contract
python3 tools/check_reader_surface.py --rendered docs/build/1
```

`READER_SURFACE_PASS` (source_files=23; rendered_pages=37). Full `Pkg.test` not run.

## Consistency Audit

```sh
rg "issue #1228" src docs/src
```

No matches under `src/` or `docs/src/`. The dev-log after-task from 2026-12-06 still names the issue; `tools/check_reader_surface.py` skips `dev-log`. README, CLAUDE.md, and `docs/PERF-plus-design.md` were not edited. No behaviour claim changed.

## GitHub Issue Maintenance

No issue comment and no PR-body edit. The user asked for a push to the existing branch only. The commit message uses `refs #1649` and does not use a closing keyword.

## What Did Not Go Smoothly

The reported CI log stopped at `:missing_docs`, before rendering. A local `makedocs` then failed the Documenter job's rendered reader-surface step on `issue #1228` inside the two public docstrings. Those parentheticals were removed and the build was run again.

## Team Learning

Unexported helpers on this package use `#` comments; a `"""` block is a public docstring even when the name starts with `_`.

## Remaining Risks

- Full `Pkg.test`, JET, and Aqua were not re-run. The diff is comments plus two sentences of public docstring prose.
- Deployment was skipped on purpose (`GLLVM_DOCS_DEPLOY=false`). This local build does not publish `gh-pages`.

## Known Limitations

The parsers are still internal. They are not listed in the manual.

## Next Command

none — the Documenter gate for this slice is the local `docs/make.jl` result above. CI on the pushed commit is the remaining confirmation.

## Rose Verdict

Rose verdict: PASS WITH NOTES — Documenter `CheckDocument` and both reader-surface checks passed; package tests and JET/Aqua were not re-run because the edit does not change a likelihood or an export.
