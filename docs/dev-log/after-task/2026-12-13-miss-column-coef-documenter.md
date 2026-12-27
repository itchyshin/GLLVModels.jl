# After Task: column_coef Documenter repair

## Goal

Clear the Documenter and reader-surface failures on the open `column_coef`
pull request without weakening Documenter strictness.

## Implemented

The API reference `@docs` block now includes `ColumnCoefTerm`,
`ColumnCoefTable`, and `GaussianColumnCoefFit`. `extract_Sigma` is documented
only on the post-fit extractors page, which already listed it, so the
Gaussian column-coef method still appears with the other `extract_Sigma`
methods. `warnonly` stays `false`.

## Mathematical Contract

No likelihood or parameterisation change. The documented object is still the
Gaussian IID marginal `y_t = X β + Z b_t + ε`, `b_t ~ N(0, Σ)`.

## Files Changed

- `docs/src/api.md` — `@docs` list for the column-coef types.
- `docs/dev-log/check-log.md`, `AGENTS.md`, this report.

No `src/`, `test/`, or `.github/` edit.

## Tests Added

None. The failure was a documentation cross-reference, and the existing
column-coef parity tests were not part of this failure.

## Benchmark Numbers

N/A — no hot-path change. The edit is an `@docs` list.

## R-Parity Verdict

Parity: N/A — change does not touch the parity surface.

## JET / Allocs / Aqua Verdicts

- JET: not run — no source change.
- Allocs: not run — no source change.
- Aqua: not run — no source change.

## Checks Run

Julia 1.13.5.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GLLVM_DOCS_DEPLOY=false julia --project=docs docs/make.jl
```

Exit 0. No Documenter `┌ Error` and no `LoadError`.

```
python3 tools/check_reader_surface.py --landing-contract
python3 tools/check_reader_surface.py --rendered docs/build/1
```

`LANDING_CONTRACT_PASS`. `READER_SURFACE_PASS source_files=23`.
`READER_SURFACE_PASS rendered_pages=37`.

## Consistency Audit

The reader-surface checker is the public-language gate for this change. It
passed on the source routes and on the rendered HTML, which includes the
expanded column-coef docstrings. No README, CLAUDE.md, or family-status claim
was edited.

## GitHub Issue Maintenance

No issue was opened, closed, or commented on. This commit stays on the
existing pull request. The commit subject uses `refs #1649` and does not use
a closing keyword.

## What Did Not Go Smoothly

The local build warned that Documenter could not auto-detect the environment,
because this shell has no `GITHUB_TOKEN`. The process still exited 0 and
wrote `docs/build/1`. CI sets that token.

## Team Learning

A new method of a name that is already in one `@docs` block must not be
listed again on a second page; new exported types with docstrings must be
named in a `@docs` block or strict `makedocs` stops.

## Remaining Risks

- `Pkg.test()`, JET, Allocs, and Aqua were not re-run. The diff does not
  touch `src/` or `test/`.
- The local Documenter warning about build-environment detection is absent
  on CI, which sets `GITHUB_TOKEN`. It did not fail the local build.

## Known Limitations

This does not change what `column_coef` fits. The non-IID markers still parse
and are refused by `fit_gaussian_column_coef`.

## Next Command

none — the Documenter and reader-surface checks requested for this repair passed.

## Rose Verdict

Rose verdict: PASS WITH NOTES — documentation strictness is unchanged and both requested checks passed; the package suite was not re-run because this commit does not change source or tests.
