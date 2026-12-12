# Truncated NB1 curvature overflow follow-up

## 1. Goal

Prevent overflow in the truncated NB1 score and Fisher and observed curvature at large means while preserving their definitions.

## 2. Implemented

Evaluate `1/expm1(a)` as `exp(-a)/(-expm1(-a))` and `exp(a)/expm1(a)^2` as `exp(-a)/(-expm1(-a))^2` for positive `a`. These are algebraically equivalent expressions. The latter is used in both curvature routes and the former in the score and Fisher normalisation; defaults and weight floor are unchanged.

## 3a. Decisions and Rejected Alternatives

Changing the curvature convention or clamping the result was not needed; stable algebra addresses the overflow. The score was included after an automatic-differentiation probe showed its overflow also invalidated curvature derivatives. Assumptions: the existing valid parameter domain makes `a` positive.

## 4. Files Touched

`src/families/truncated_nbinom1.jl`; `test/auto/test_truncated_nb1_curvature_1664.jl`; `docs/dev-log/check-log.md`; `AGENTS.md`; this report.

## 5. Checks Run

On PR #1664 head `a06ce79d58e9448bc7e18fc62ce8f55b28cfb7c7`, Julia 1.12.6, `JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1`, bounds checks:

- Before fix, `julia +1.12 --check-bounds=yes --project=. test/auto/test_truncated_nb1_curvature_1664.jl`: 8 pass, 4 fail, exit 1.
- After curvature-only fix, the same standalone file had 12 value passes and 3 derivative failures, exit 1.
- Final `julia +1.12 --check-bounds=yes --project=. -e 'include("test/auto/test_truncated_nb1_curvature_1664.jl"); include("test/auto/test_truncated_nbinom1_parity.jl")'`: 15/15 new and 80/80 existing, exit 0.
- Full suite, Documenter, JET, Aqua, allocations and benchmarks not run.

## 6. Tests of the Tests

The original four large-mean curvature comparisons failed before the first fix; the three derivative checks failed before the second. Value checks compare with higher-precision evaluation at μ=1, 100, 1000, φ=0.5 and y=1, 1000; derivatives at μ=1000 are checked for finiteness only.

## 7a. Issue Ledger

Follow-up to PR #1664. The pre-existing curvature-census golden-set decision Q-T2 remains open; no test expectation was changed. PR #1705 touches a separate docstring in the same source file and was not incorporated.

## 8. Consistency Audit

Both curvature routes, score and neighboring automatic derivatives were checked. The existing R fixture, ordinary-grid curvature-versus-AD tests, fit and recovery checks pass; the fixture is not a live R fit or broad parity certificate. Rose verdict: PASS WITH NOTES for the source and affected tests. The census decision and full checks remain open.

## 9. What Did Not Go Smoothly

A curvature-only rewrite left automatic derivatives non-finite because of the adjacent score/Fisher expression. The worktree used a same-lane manifest from an identical Project.toml. Graft returned an unrelated workspace index.

## 10. Known Residuals

Full suite, quality tools, docs build and live R parity were not run. High-mean derivative magnitude was not independently benchmarked, only finiteness tested. The R constructor does not supply a fitted truncated-NB1 twin in this source's documented scope.

## 11. Team Learning

Memory receipt: canonical and repository instructions guided ownership and evidence boundaries; `route.py .` found no LOAD-FIRST manifest. Golden Set statement: NOT CHECKED; no verdict claimed. Test dual-number derivatives as well as function values after replacing an overflow-prone exponential.

## 12. Cross-Product Coverage

Covers the Julia score and Fisher and observed curvature for the tested truncated NB1 inputs. This does NOT cover other families, all parameter extremes, live R fit parity, or full model recovery.
