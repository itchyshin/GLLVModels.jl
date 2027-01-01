## 1. Goal

Prevent generic information-criterion methods from treating the nominal coordinate count of a named COM-Poisson fit as a validated penalty.

## 2. Implemented

The private named `_COMPoissonRankSourcesFit` now raises an `ArgumentError` for StatsAPI AIC, AICc and BIC. The error identifies the requested criterion and directs users to `criterion=:blocked_cv` for named rank selection. Function bindings exposed by the package observe the same dispatch.

## 3a. Decisions and Rejected Alternatives

The fit remains a StatsAPI statistical model. Its `dof` method still reports the nominal coordinate count used by the package for shape and fit diagnostics. `coef`, `nobs` and `loglikelihood` keep their current meanings. The guard applies to this private fit type across interior and active boundaries.

## 4. Files Touched

- `src/structured_compoisson_rank.jl`
- `test/auto/test_structured_compoisson_rank.jl`
- `docs/dev-log/check-log.d/2026-12-16-compoisson-fit-ic-guard.md`
- `docs/dev-log/after-task/2026-12-16-compoisson-fit-ic-guard.md`

The ignored coevolution receipt is `.unlazy/rank-selection/compoisson-boundary/julia/package-g79/`.

## 5. Checks Run

From the exact private branch after G77 schema commit `89923763e3aa3f5d80df6ec713ff1e7dd0b574ae`:

```sh
env JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_LOAD_PATH='@:@stdlib' timeout 300 julia --startup-file=no --project=. -e 'using LinearAlgebra; BLAS.set_num_threads(1); include("test/auto/test_structured_compoisson_rank.jl")'
```

Julia 1.13.4 passed all 109 focused checks, including 19 direct fitted-object tests. Existing route tests verified criterion refusals. The direct fit object was constructed deterministically. No additional fold was trained. Byte comparison confirmed that the structured-rank selector, native COM-Poisson family and dependency files are unchanged. The private helper's entire model, optimizer and rank-scoring region is byte-identical to G77.

## 6. Tests of the Tests

On the previous source, the ten new criterion-error assertions failed because generic methods returned values. Ordinary structured fit controls still calculated AIC, AICc, and BIC from their established generic methods after the new narrow type-specific error dispatch.

## 7a. Issue Ledger

The preexisting nominal-count route could return a number through generic StatsAPI despite the named selector refusing IC scores. All three generic routes and the model package's AIC/BIC aliases are now guarded for this fit type.

## 8. Consistency Audit

The constructed boundary fit preserved its coefficients, likelihood, 46 observations and nominal coordinate count of 10. This change does not change the G77 training results or reclassify the G70 grid. The optimizer and selection source regions are tied to their previously tested revision.

## 9. What Did Not Go Smoothly

The baseline direct fit returned nominally penalized criterion values. The focused regression now fails if any such value returns for this fit type.

## 10. Known Residuals

This checkpoint leaves information-criterion calibration and the next complete package-grid run as separate work.

## 11. Team Learning

Memory receipt: The prior fitted-object and exact G77 source receipts defined the method scope. The ordinary methods were verified on the installed package current source.

Golden Set: The direct constructed fit, ordinary fit, and separate named-selector guard tests cover this narrow method change. No package-wide suite was required in this checkpoint.

## 12. Cross-Product Coverage

The evidence covers StatsAPI AIC, AICc and BIC for the private named Julia COM-Poisson fit and the package's corresponding aliases. It does NOT cover a new fitted criterion, ordinary unrelated fit changes, a grid result, or any calibration.
