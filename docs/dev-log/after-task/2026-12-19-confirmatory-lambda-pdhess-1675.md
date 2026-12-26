# After Task: repeated-measures profile pdHess matches TMB

## Goal

Stop the Julia 1 CI failure on PR #1675 in `test/auto/test_confirmatory_lambda_1649.jl` lines 437 and 439, where the two-level unique=TRUE unit profile skipped a different loading than the frozen gllvmTMB fixture.

## Implemented

`_slc_twolevel_profile` was deciding the skip from a ForwardDiff Hessian of the no-residual log-variance likelihood, evaluated at an L-BFGS landing that stops on a flat objective while the free gradient is still about `1e-6`. That Cholesky result changes with the Julia version: 1.10 skipped entry 1, and 1.13 skipped entry 3 (locally also entry 4).

The skip now uses the same ingredients as TMB `pdHess` on this model: the fixed observation SD `max(sd(y)/1000, 1e-6)` that gllvmTMB keeps when the within-unit diagonal absorbs the residual, a central-difference Hessian of the gradient with step `0.001` on the free log-SD coordinates, and a Cholesky check. The reported likelihood ratio is still the existing two-level fit.

On the CSV the test reads, gllvmTMB 0.9.1 at `79f276a` keeps all four unit profile cells (`pdHess` TRUE, pin-1 LR `20.963938563696`). The fixture had recorded entry 1 as skipped. That skip is not what the same engine returns on the CSV: a fresh fit of the in-memory generator responses skips entries 1 and 3, and a `5e-15` CSV round-trip keeps all four. The fixture unit profile block now records the CSV refit. The test assertions themselves were not edited.

## Files Changed

- `src/confirmatory_lambda.jl` — TMB-style `pdHess` for two-level profile retention.
- `test/fixtures/confirmatory_lambda_retention_extend_1649.json` — unit profile LR, skip counts, and note, re-read from gllvmTMB on the CSV.
- `docs/dev-log/after-task/2026-12-19-confirmatory-lambda-pdhess-1675.md` — this report.

## Tests

Julia 1.13.5 and Julia 1.10.14, `JULIA_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`:

- `test/auto/test_confirmatory_lambda_1649.jl`: 15 + 27 + 12 + 73 + 42 passed, 0 failed, on both versions.
- `test/auto/test_confirmatory_lambda_extend_1649.jl`: 25 passed on 1.13.5; 27 passed on 1.10.14; 0 failed.
- `test/auto/test_confirmatory_lambda_phylo_w_1649.jl`: 23 + 66 passed, 0 failed, on both versions.
- `test/test_loading_profile_confirmatory.jl` on 1.13.5: 10 passed, 1 broken (pre-existing), 41 passed, 0 failed.

Full `Pkg.test()` was not run.

## R-parity verdict

On the CSV fixture, the unit profile skip set now matches the live gllvmTMB refit: no cell skipped. The p = 6 within-unit profile still skips exactly `(1,1)`.

## Remaining risk

The within-unit block of the p = 4 fixture was left as recorded. Live gllvmTMB on the CSV currently skips `(4,1)` and `(4,2)` there; the test only compares the overlap cells both sides already completed, and those cells still match.
