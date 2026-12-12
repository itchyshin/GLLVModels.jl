# Saturated cloglog curvature for #1182

## 1. Goal

Match the observed Laplace curvature to the stable cloglog log density at a cell whose probability was clamped. The base was `994348f0fba545e8f3c39038927d27791a71c8c1`.

## 2. Implemented

At a clamped cloglog probability, reuse the observed tail curvature already calculated for the mode step. At an unclamped probability, dispatch to the original ForwardDiff method.

## 3a. Decisions and Rejected Alternatives

The fit retains its observed Hessian selector. The regression uses a one-site model whose conditional mode remains in the clamped probability region. A separate note covers the predictor clamp and search rule.

## 4. Files Touched

- `src/families/binomial.jl`
- `test/test_binomial_saturated_mode.jl`
- `docs/dev-log/check-log.md`
- `AGENTS.md` phase snapshot
- `docs/dev-log/after-task/2026-12-12-saturated-cloglog-1182.md`

## 5. Checks Run

Julia 1.12.6 with bounds checks enabled. The base gave 26 passes and three failures. All 74 affected checks passed on the candidate.

```sh
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1 nice -n 5 julia +1.12 --startup-file=no --check-bounds=yes --project=. -e 'using Test; include("../1182-clipping-evidence.jl"); @testset verbose=true "#1182 base verification" begin include("test/test_binomial_saturated_mode.jl"); include("../1182-regression.jl") end'
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1 nice -n 5 julia +1.12 --startup-file=no --check-bounds=yes --project=. -e 'using Test; @testset verbose=true "#1182 verification" begin include("test/test_binomial_saturated_mode.jl"); include("test/test_binomial_laplace.jl"); include("test/test_cloglog_likelihood.jl"); include("test/test_ordinal_probit_saturated_mode.jl") end'
```

R 4.6.0 `uniroot` gave a conditional mode of -0.54302472109879363 and a Laplace value of -54.452617812030148 on the regression. The same site is checked against the file's BigFloat reference.

```sh
Rscript --vanilla -e 'eta <- 4; loading <- 0.01; score <- function(z) z + loading * exp(eta + loading * z); z <- uniroot(score, c(-2, 0), tol=.Machine$double.eps)$root; u <- exp(eta + loading * z); cat(sprintf("%.17g\n", -u - z^2/2 - log1p(loading^2*u)/2))'
```

## 6. Tests of the Tests

At predictor 4 with a Bernoulli failure, the base reported zero curvature in place of 54.598150033144236. The resulting site value differed from both independent references by about 0.002708.

## 7a. Issue Ledger

Stacked on #1182. The clipped-predictor score goes to the maintainer decision log. Cursor holds the ordinal source file for #1719.

## 8. Consistency Audit

The observed weight now differentiates the conditional log density used at the clamped probability. The competing changes in #1720 store trial counts, and #1718 is an interrupt-handling change. Their sampled hunks address separate behavior.

## 9. What Did Not Go Smoothly

The parent head has several active overlapping files. The branch keeps the change inside binomial curvature and its regression.

## 10. Known Residuals

Full package, quality-tool and documentation checks remain pending. The R calculation directly checks the one-site scalar model.

## 11. Team Learning

Test a site that remains saturated at the mode, since a correct mode can otherwise hide a missing determinant term. Memory receipt: the exact-head preflight and existing cloglog leaf tests defined the validation scope. Golden Set: all three new assertions reproduced the bug before the edit.

## 12. Cross-Product Coverage

The checks cover the saturated cloglog determinant, existing binomial Laplace cases, the pinned cloglog test and the parent ordinal smoke tests.
<!-- does NOT cover: extreme predictor clipping policy, a new ordinal fix, or a live fitted R engine comparison. -->

Rose verdict: PASS WITH NOTES for the source change and affected test files. Full integration remains open.
