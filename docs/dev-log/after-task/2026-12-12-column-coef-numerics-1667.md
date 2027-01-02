# Column coefficient checks for #1667

## 1. Goal

Reproduce the covariance start, small-residual-variance likelihood, and overlap allocation findings on #1667 at `0f8d55598ca29e6b1d8e2752558db41301391b99`.

## 2. Implemented

Write the covariance starts through a view of the optimizer vector. Evaluate the Gaussian quadratic as the sum of the squared residual after solving for the random coefficients and the squared coefficients, with the residual term scaled by its variance. Use the singular values of the shared trait direction and the orthogonal trait directions for the overlap check.

## 3a. Decisions and Rejected Alternatives

A view retains the existing Cholesky packing and three planned starts. The rearranged Gaussian quadratic uses the same marginal covariance. The overlap check retains its relative rank tolerance of `1e-8`. The four pinned R cases define the scope of the cross-engine comparison.

## 4. Files Touched

- `src/column_coef.jl`
- `test/auto/test_column_coef_numerics_1667.jl`
- `test/auto/test_column_coef_parity.jl`
- `docs/dev-log/check-log.md`
- `AGENTS.md` phase snapshot
- `docs/dev-log/after-task/2026-12-12-column-coef-numerics-1667.md`

## 5. Checks Run

Julia 1.12.6, one Julia thread, one BLAS thread and bounds checks enabled.

```sh
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1 nice -n 5 julia +1.12 --startup-file=no --check-bounds=yes --project=. -e 'using Test; @testset "#1667 regressions" begin include("../1667-regression.jl") end'
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1 nice -n 5 julia +1.12 --startup-file=no --check-bounds=yes --project=. ../1667-overlap-regression.jl
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1 nice -n 5 julia +1.12 --startup-file=no --check-bounds=yes --project=. -e 'using Test; @testset verbose=true "#1667 verification" begin include("test/auto/test_column_coef_numerics_1667.jl"); include("test/auto/test_column_coef_parity.jl") end'
```

The first command failed all three assertions at the base head. The second command passed three guard checks and failed the allocation check with 9,840,464 bytes. The tested overlap routine still matched the base. The last command passed 149 of 149, including 138 existing fixture assertions and four new comparisons at the R fixture parameters. The greatest absolute difference in the existing fitted log-likelihood comparisons was 1.65e-12. Both before-fix scripts are represented by the corresponding testsets in the new file.

## 6. Tests of the Tests

With zero optimizer iterations, both covariance layouts returned a covariance outside the three planned starts at the base. The base likelihood was 0.5 log units above the independent diagonal Gaussian result. The allocation test warms the same method before checking the byte ceiling.

## 7a. Issue Ledger

Stacked on #1667. The duplicate random-design finding went to the maintainer decision log because rejecting the design or pooling its variances requires a model-input or estimand decision. The documentation repairs in draft #1704 have their own lineage.

## 8. Consistency Audit

The solved coefficients satisfy the normal equations for the current marginal likelihood. An orthogonal basis for the traits isolates a block containing the common fixed design and one random column. Each other trait direction contributes the norm of that random column. Rose reviewed both identities, the covariance view, and the shared rank cutoff.

## 9. What Did Not Go Smoothly

Concurrent jobs made environment setup and GitHub reads slow. The project-context report validator stopped on the existing Totoro T4 acceptance ledger syntax. The report-only structure check passed from the lane directory.

## 10. Known Residuals

Full package, quality-tool, and documentation checks remain pending. The comparison uses the checked-in R fixture generated with gllvmTMB 0.9.1 at `1763c294`. A fresh R fit was outside this comparison.

## 11. Team Learning

Test the covariance start as a parameter vector. Exercise the overlap guard directly to reproduce the allocation problem without exhausting memory. Memory receipt: the GLLVM.jl LOAD-FIRST manifest and path-level lane preflight informed the exact-head and scope checks. Golden Set: the package-specific regressions cover the observed failure modes.

## 12. Cross-Product Coverage

The checks cover four Gaussian IID response-column cases, two covariance starts, one diagonal Gaussian limit, and the overlap guard.
<!-- does NOT cover: other dependence sources, the full Julia package suite, or a current R build. -->

Rose verdict: PASS WITH NOTES. The focused source and fixture evidence supports a draft. Full integration remains open.
