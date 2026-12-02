# After Task: Named ArgumentError for unsupported formula terms, family markers and `numlv` (refs #1190)

## Goal

On the `gllvm(@formula)` / covariate route, replace raw `UndefVarError` / `MethodError` for `offset()`, `scale()`, `poly()`, family markers with no covariate route, `family = "poisson"`, and a misspelled `numlv` keyword with an `ArgumentError` that names the problem. Do not implement `offset()` or `poly()` as formula terms.

## Implemented

`gllvm` walks the formula RHS and refuses `offset()`, `scale()` and `poly()` by name. `offset` and `poly` are exported stubs so `@formula` can resolve the names instead of `UndefVarError` in the caller; the fitter still throws. The covariate-route else-branch refuses a String/Symbol/Type/vector family with the same `_unimplemented_family_error` used on the no-X route, and refuses a marker with no `_cov_default_link` method. `numlv` is refused at the start of `gllvm` (both `y ~ 1` and `y ~ 1 + x`). Accepted keywords such as `iterations` are unchanged. Missing values in a covariate were already this kind of error and were not retouched.

## Mathematical Contract

N/A — input validation only. Likelihood, packing and Λ orientation are unchanged.

## Files Changed

- `src/formula.jl`: stubs, RHS walk, covariate-route family/keyword check, docstring sentence.
- `src/families/fit_gllvm.jl`: `_unimplemented_family_error` extracted so the covariate route shares the no-X String-family message.
- `src/GLLVModels.jl`: export `offset` and `poly`.
- `test/auto/test_formula_unsupported_refusals_1190.jl`: new auto test.
- `news/formula-unsupported-refusals-1190.md`: news fragment.
- `docs/dev-log/check-log.md`: this run.
- This after-task report.

## Tests Added

`test/auto/test_formula_unsupported_refusals_1190.jl` (39 passed). Clause: malformed-input / failure path; each case would have been `UndefVarError` or `MethodError` on main. Neighbor `test/test_formula_missing_covariate.jl` (21) and `test/test_formula_default_x_guard.jl` (4) unchanged.

## Benchmark Numbers

N/A — no hot-path change. The new checks run once at `gllvm` entry.

## R-Parity Verdict

Parity: N/A — change does not touch the parity surface. R `gllvmTMB` already refuses these with readable messages; this matches the error *type*, not a fitted likelihood.

## JET / Allocs / Aqua Verdicts

- JET: not run (input-validation only; no hot path).
- Allocs: N/A.
- Aqua: not run (`Pkg.test` not run). New exports have docstrings.

## Checks Run

Julia 1.10.14, `JULIA_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`.

```
julia --project=. --threads=1 --startup-file=no -e 'using Test; include("test/auto/test_formula_unsupported_refusals_1190.jl"); include("test/auto/test_news_fragments.jl")'
```

formula covariate route: named ArgumentError instead of a raw MethodError (#1190) | 39 passed, 0 failed, 1m04.1s
news fragments | 9 passed, 0 failed

```
julia --project=. --threads=1 --startup-file=no -e 'using Test; include("test/test_formula_missing_covariate.jl"); include("test/test_formula_default_x_guard.jl")'
```

formula covariate columns with a Missing in the element type | 21 passed, 0 failed, 2m14.3s
gllvm(formula, Y, data) refuses X on the default route (#742) | 4 passed, 0 failed, 2.4s

Full `Pkg.test` not run.

## Consistency Audit

`rg "offset\\(\\)|scale\\(\\)|poly\\(\\)" src/formula.jl docs README.md`: new docstring sentence in `gllvm`; stubs and the RHS walk. No capability-matrix or parity claim changed. Open PR #1328 covers a related slice on another branch; this PR is the remaining formula-route messages, including `offset()` / `poly()` which `@formula` cannot see unless the names exist.

## GitHub Issue Maintenance

No issue comment, close, or assignment. Draft PR uses `refs #1190` only.

## What Did Not Go Smoothly

`offset` / `poly` fail inside `@formula` in the caller, so a check inside `gllvm` never ran until the names were exported as stubs. `scale` is found (`Statistics.scale`) and then `MethodError` on `Float64`; the RHS walk refuses it by `nameof`. A keyword allow-list was not added: only `numlv` is named, so accepted keywords such as `iterations` keep working.

## Team Learning

When a StatsModels term is looked up in the caller, an exported stub plus a named refusal is the way to replace `UndefVarError` without implementing the term.

## Remaining Risks

- Open PR #1328 may overlap on family/keyword/`scale` messages; rebase/conflict is a merge-time concern, not a runtime one.
- `fit_gllvm(...; numlv = 1)` (no formula) is still a raw `MethodError`; this PR is the formula/covariate route only, as requested.
- Other misspelled keywords (`ninit`, `max_iter`, …) are still `MethodError` on closed keyword lists; a full allow-list was rejected on #1328 as a behaviour change.

## Known Limitations

`offset()` and `poly()` are still not implemented as formula terms. Use the `offset` keyword, or compute the column first.

## Next Command

None for this slice. Remaining #1190 items (non-formula `fit_gllvm` keyword typos; other misspelled keywords) are out of this PR.

## Rose Verdict

Rose verdict: PASS WITH NOTES — formula/covariate messages only; `offset()`/`poly()` remain unimplemented; `fit_gllvm` `numlv` and a keyword allow-list are out of scope.
