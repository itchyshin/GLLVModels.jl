# Known covariance numerical checks for #1665

## 1. Goal

Reproduce the covariance symmetry and Poisson mode findings on #1665 at `76ce931b286de6e41f4a4e62f372788693a38a78`.

## 2. Implemented

Calculate each off-diagonal block covariance once and store it in both triangular entries. Dampen the Float64 Poisson Newton direction when its largest increase exceeds one. The existing stopping test uses the norm of the original direction.

## 3a. Decisions and Rejected Alternatives

Damping uses `log1p(m)/m` with `m` the largest increase. The Poisson part of the directional curvature grows by at most `exp(t*m)` after a fraction `t` of that direction. Integrating the bound gives a decreasing step. The Float64 mode seeds the existing automatic differentiation updates.

## 4. Files Touched

- `src/meta_v.jl`
- `src/meta_v_extra.jl`
- `test/auto/test_meta_v_numerics_1665.jl`
- `test/auto/test_parity_miss_meta_V.jl`
- `docs/dev-log/check-log.md`
- `AGENTS.md` phase snapshot
- `docs/dev-log/after-task/2026-12-12-meta-v-numerics-1665.md`

## 5. Checks Run

Julia 1.12.6 with bounds checks enabled.

```sh
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1 nice -n 5 julia +1.12 --startup-file=no --check-bounds=yes --project=. -e 'using Test; include("../1665-boundary-evidence.jl"); @testset verbose=true "#1665 regressions" begin include("../1665-regression.jl") end'
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1 nice -n 5 julia +1.12 --startup-file=no --check-bounds=yes --project=. -e 'using Test; @testset verbose=true "#1665 verification" begin include("test/auto/test_meta_v_numerics_1665.jl"); include("test/auto/test_parity_miss_meta_V.jl") end'
```

The base gave five failures and one error among six regression checks. The affected files passed 251 of 251 on the candidate, including 20 checks for scaled copies of the ten source-pinned R covariance fixtures. Across the original unscaled blocks, the greatest absolute covariance difference was 3.47e-18. The greatest absolute difference in the existing Poisson fit comparisons was 4.40e-7.

## 6. Tests of the Tests

The base generated an asymmetric known covariance at both scales and its larger block was rejected by the exact-pair layout. The large-count conditional mode produced a non-finite Poisson mean. The new checks include a conditional score norm after the solve.

## 7a. Issue Ledger

Stacked on #1665. The Gaussian residual-scale search bound and the exact-pair trait-label contract have separate maintainer decision notes.

## 8. Consistency Audit

The mirrored block retains the compound-symmetry formula and diagonal evaluation. Gauss checked the damping argument for a positive-definite precision matrix. The fit objective and convergence tests use their existing expressions.

## 9. What Did Not Go Smoothly

The base accepted a Gaussian log residual SD at the upper search bound for the two-response example. Solving that case requires a separate decision about the fit's reported convergence.

## 10. Known Residuals

Full package, quality-tool and site checks remain pending. The R comparison uses the recorded fixtures with the existing scorecard tolerance.

## 11. Team Learning

Check symmetry at scales that expose rounding to downstream input guards. Reproduce failure in an inner mode before testing the outer fit. Memory receipt: the project LOAD-FIRST and per-file preflight guided exact-source validation. Golden Set: the before and after runs provide six regression assertions for the sampled defects.

## 12. Cross-Product Coverage

The checks cover known covariance blocks, the Poisson conditional mode, and the existing fitted and exact-pair R fixture cases.
<!-- does NOT cover: full-package checks, the Gaussian search bound design, or a new R fit. -->

Rose verdict: PASS WITH NOTES. The source and affected checks support a draft. Full integration remains open.
