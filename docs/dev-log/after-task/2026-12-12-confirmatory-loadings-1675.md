# Confirmatory loading regressions for #1675

## 1. Goal

Reproduce the zero-loading varimax failure and the absent-group auto-anchor failure at `9a0b5f9151f231d7ec5906aa7a4522f0e21894be`.

## 2. Implemented

Use unit scale for a zero loading row in Kaiser normalization, so that row contributes zeros to the rotation criterion. When automatically choosing an anchor, consider groups with members in the supplied species table.

## 3a. Decisions and Rejected Alternatives

The anchor choice remains the first eligible species within the first supplying group. An absent group already warns and is skipped in the matrix construction. The recommendation about constraints in rotated coordinates belongs to the separate retention decision.

## 4. Files Touched

- `src/confirmatory_lambda.jl`
- `test/auto/test_confirmatory_lambda_numerics_1675.jl`
- `test/auto/test_confirmatory_lambda_1649.jl`
- `docs/dev-log/check-log.md`
- `AGENTS.md` phase snapshot
- `docs/dev-log/after-task/2026-12-12-confirmatory-loadings-1675.md`

## 5. Checks Run

Julia 1.12.6 with bounds checks enabled.

```sh
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1 nice -n 5 julia +1.12 --startup-file=no --check-bounds=yes --project=. -e 'using Test; include("../1675-rotation-evidence.jl"); @testset verbose=true "#1675 base verification" begin include("../1675-regression.jl"); include("test/auto/test_confirmatory_lambda_1649.jl"); include("test/auto/test_confirmatory_lambda_extend_1649.jl"); include("test/auto/test_confirmatory_lambda_phylo_w_1649.jl") end'
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1 nice -n 5 julia +1.12 --startup-file=no --check-bounds=yes --project=. test/auto/test_confirmatory_lambda_numerics_1675.jl
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1 nice -n 5 julia +1.12 --startup-file=no --check-bounds=yes --project=. -e 'using Test; @testset verbose=true "#1675 affected files" begin include("test/auto/test_confirmatory_lambda_numerics_1675.jl"); include("test/auto/test_confirmatory_lambda_1649.jl"); include("test/auto/test_confirmatory_lambda_extend_1649.jl"); include("test/auto/test_confirmatory_lambda_phylo_w_1649.jl") end'
```

The base run gave 276 passes, 4 failures and 2 errors. The two new testsets account for one failure and both errors. The focused candidate run passed all four new assertions. The affected run gave 282 passes and three failures. Those three failed the same expressions on the base. The two additional matrix comparisons use the documented R auto-anchor example and add a group with no species.

## 6. Tests of the Tests

The first reproducer reached SVD with a non-finite normalized row. The second warned about the absent group and then attempted to anchor it. Both candidate checks now pass. The R-pinned matrix comparison still yields the same constraints after the absent-group warning.

## 7a. Issue Ledger

Stacked on #1675. Separate decision notes record the coordinate mismatch for rotated suggestions, the finite negative likelihood-ratio rule, and the inherited test failures.

## 8. Consistency Audit

The three inherited failures are the retention note, the likelihood-ratio missing-value pattern, and the seeded Hessian exception. Base and candidate logs show the same expressions fail. The added tests preserve the pinned expectations.

## 9. What Did Not Go Smoothly

The base retention suite has three failures before the new source is loaded. The after run reproduces all three.

## 10. Known Residuals

The inherited retention assertions, full package checks, quality tools, and documentation checks remain open.

## 11. Team Learning

Compare failed expressions across a stack, since adding a regression can shift line numbers. Memory receipt: exact-head comparison and the preflight ownership check established the scope. Golden Set: the two sampled failure paths were observed before either source edit.

## 12. Cross-Product Coverage

The evidence covers the zero-row rotation kernel, auto-anchor selection, and the affected confirmatory tests at their recorded fixtures.
<!-- does NOT cover: a retention-coordinate redesign, full-package checks, or a resolved inherited failure. -->

Rose verdict: PASS WITH NOTES for the focused regressions. The three inherited failures block full integration.
