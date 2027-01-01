# Cross-kernel Float64 overflow follow-up

## 1. Goal

Reject finite matrix entries that become non-finite when converted to Float64 in `make_cross_kernel`.

## 2. Implemented

The shared matrix conversion helper checks its converted matrix and raises the existing argument-specific `ArgumentError` before downstream calculations. It retains the pre-conversion missing and finite check.

## 3a. Decisions and Rejected Alternatives

The check is after conversion as well as before it: checking only the original input misses overflow, while checking only after conversion loses the missing-value diagnostic from PR #1716. No thresholds, API signatures, or mathematical model were changed. Assumptions: none beyond the existing Float64 storage contract.

## 4. Files Touched

- `src/cross_kernel.jl`: converted-value check.
- `test/auto/test_cross_kernel_missing_input.jl`: overflow and valid BigFloat cases.
- `docs/dev-log/check-log.md`, `AGENTS.md`: receipts. (Added when PR #1728 was combined with others on 2026-12-25: these two edits were not taken.)
- This report.

## 5. Checks Run

On PR #1716 head `89045788120a1030c5b293148da667196f79d289`, Julia 1.12.6, `JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1`, with `--check-bounds=yes`:

- Before fix: `julia +1.12 --check-bounds=yes --project=. test/auto/test_cross_kernel_missing_input.jl`: existing tests 9/9; new tests 1 passed, 3 failed, exit 1.
- After fix: `julia +1.12 --check-bounds=yes --project=. -e 'include("test/auto/test_cross_kernel_missing_input.jl"); include("test/test_cross_kernel.jl"); include("test/test_cross_kernel_fit.jl")'`: 34/34 passed, exit 0.
- Full `Pkg.test()`, core suite, Documenter, JET, Aqua and allocation checks not run. No benchmark: validation path only.

## 6. Tests of the Tests

The three new overflow assertions failed against the exact PR head, while the ordinary BigFloat control passed. The tests exercise all three matrix arguments and their named diagnostics.

## 7a. Issue Ledger

Follow-up to open PR #1716; no issue was opened or changed. No external publication performed.

## 8. Consistency Audit

The helper is shared by `A_H`, `A_P`, and `W`; each is tested. Existing missing, NaN, Inf and normal-input checks remain green. No likelihood, packing, tolerance or estimator changes. This is a local source audit; Rose verdict: FAIL for task closure until the full project checks and publication review are completed.

## 9. What Did Not Go Smoothly

The first test run could not load Optim because the fresh worktree had no manifest. A manifest from the same lane with identical Project.toml was used; the initial environment failure is not a regression result. The repository graph was unavailable for this worktree and Graft returned an unrelated index. The route lookup for `.` found no manifest.

## 10. Known Residuals

Full suite, JET, Aqua, allocation checks, documentation build and R parity were not run. The result does not establish R–Julia parity or numerical accuracy. Publishing remains with the coordinating lane. The project-specific LOAD-FIRST and Golden Set were not consulted.

## 11. Team Learning

Memory receipt: the canonical operating contract and repo instructions shaped the ownership and source-bound checks. `route.py .` returned no LOAD-FIRST manifest; no project guard was loaded. Golden Set statement: NOT CHECKED; no Golden Set verdict is claimed.

A finite higher-precision value can overflow during conversion; validate both the input and the representation used downstream.

## 12. Cross-Product Coverage

Covers the three matrix inputs on the Julia `make_cross_kernel` route. This does NOT cover other conversion sites or the R implementation.
