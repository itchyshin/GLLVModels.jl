# After Task: one-arg confint on Laplace fits (#1628)

## Goal

`confint(fit)` on a Laplace family fit should raise the same `ArgumentError` as `confint(fit; y = Y)`, telling the caller to use `confint(fit, Y)`.

## Implemented

`confint(fit::_CIFit; y, kwargs...)` required the keyword `y`, so a one-argument call raised `UndefKeywordError` before the method body. `y` now defaults to `nothing`, and the body still throws the existing positional-`Y` `ArgumentError`. All 46 concrete types in `_CIFit` share that method, including `PoissonFit`. The positional method `confint(fit, Y; ...)` is unchanged.

## Mathematical Contract

No likelihood, packing, or interval formula changed. This is the calling-convention error path only.

## Files Changed

- `src/confint_family.jl` — default `y = nothing` on the `_CIFit` trap; one docstring sentence.
- `test/test_confint_y_keyword_1524.jl` — one-arg `ArgumentError` on a Poisson fit, and a dispatch lock that every `_CIFit` leaf uses that method.
- `docs/dev-log/check-log.md` — this run's tally.
- `docs/dev-log/after-task/2026-12-13-confint-poisson-onearg-1628.md` — this report.

## Tests Added

`test/test_confint_y_keyword_1524.jl`: the one-arg assertions satisfy the "failed before the fix" clause. On `origin/main` the same Poisson call raised `UndefKeywordError`, so `@test one isa ArgumentError` fails there. The sibling `which` loop locks that every `_CIFit` leaf dispatches to that same method (46 types). It would have passed before the default, because the types already shared the required-keyword method.

Local tally, Julia 1.10.14, 1 thread:

- `confint y keyword guard (refs #1524)`: 8 passed, 0 failed, 25.7s
- `confint one-arg method shared by Laplace fits (refs #1628)`: 48 passed, 0 failed

## Benchmark Numbers

Benchmarks: N/A — no hot-path change. The edit is the error method that runs only when `Y` is omitted.

## R-Parity Verdict

Parity: N/A — the change does not touch the likelihood, the parameterisation, or the `confint(fit, Y)` numerics.

## JET / Allocs / Aqua Verdicts

- JET: not run — error-path signature default only; no numerical hot path.
- Allocs: not run — same reason.
- Aqua: not run — no export, dependency, or `Project.toml` change.

## Stale-wording

No README, CLAUDE.md, or capability-status edit. The `confint` docstring now states that `confint(fit)` and `confint(fit; y = Y)` throw an `ArgumentError` naming `confint(fit, Y)`.

## Remaining risks

Full `Pkg.test()` (Aqua/JET included) was not run. The positional interval route was exercised by the existing `confint(f, Y) isa NamedTuple` assertion in the same file.

## Rose audit verdict

Rose verdict: PASS WITH NOTES — focused tests passed; the full suite, JET, and Aqua were not run. No likelihood or public signature of `confint(fit, Y)` changed.
