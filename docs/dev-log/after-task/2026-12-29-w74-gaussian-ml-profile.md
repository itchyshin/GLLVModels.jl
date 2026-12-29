# Wave 74 Gaussian ML profile precision

## 1. Goal

Advance the exact Gaussian checks in #1280 by keeping the ML profile
accurate when a large fixed-effect mean leaves a small residual.

## 2. Implemented

For a site vector `v` and covariance `D + LL'`, solve
`z = (I + L'D⁻¹L)⁻¹L'D⁻¹v`. The stack of `D⁻¹/²(v - Lz)` and
`z` has squared norm `v'(D + LL')⁻¹v`. The objective and parameter
recovery use this map to solve GLS by QR and evaluate the residual quadratic.
Both keep the Gaussian normalizing constant and profile the residual
variance as the quadratic divided by the number of responses.

The cached cross-products still supply the quadratic when it exceeds
`1e-8` times the squared triangle-inequality bound on the weighted
residual norm. If that comparison fails, the code evaluates the residuals
directly. The same check applies with zero fixed-effect coefficients.

## 3a. Decisions and Rejected Alternatives

I chose the Gaussian ML comparison in #1280 because it exposed a separate
failure in `src/profile.jl`. Wave 68 already covers the fixed-parameter
likelihood in PR #2301. The residual calculation applies to both the
likelihood and parameter recovery, so they agree at the same parameters.

## 4. Files Touched

- `src/profile.jl`
- `test/auto/test_w74_gaussian_ml_profile.jl`
- `docs/dev-log/check-log.d/2026-12-29-w74-gaussian-ml-profile.md`
- `docs/dev-log/after-task/2026-12-29-w74-gaussian-ml-profile.md`
- `/tmp/codex-w74/logs/prbody-GLLVModels.jl.md`

## 5. Checks Run

Julia 1.13.5 passed 2,985 focused assertions with bounds checking.
The check log lists the files and counts. A dense base R 4.6.2 calculation reproduced the two gllvmTMB
likelihoods within `5.87e-11` for ML and `3.55e-11` for REML at the
stored loading-to-residual ratios. The fixture names gllvmTMB
`79f276a56ed3c2c48fadc38c96e6e0feb514a668` and the response CSV
matches its recorded SHA-256.

## 6. Tests of the Tests

On base `b4dcbe1`, the first regression run had 9 passes, 2 failures
and 2 errors. At a fixed-effect shift of `2^27`, the old GLS profile
returned an infinite log-likelihood and a zero residual SD. The cached
quadratic was negative and raised a domain error. The dense R reference
gives log-likelihood `-2.2240421195477111` and residual SD
`0.20549614690204651`.

## 7a. Issue Ledger

#1280 remains open. This change adds evidence for the Gaussian ML
comparison and tests the analytically profiled scale at the R REML fit.

## 8. Consistency Audit

Reviewed calls from `src/fit.jl`, `src/bootstrap_sigma_r.jl`, and
`src/phy_unique_modes.jl`. The response and design retain the
trait-by-site order. The tests exercise both loading blocks and the
normalizing constant, fixed-effect translation, the analytic profile
score, and the cached objective with and without a design. The existing
`docs/src/api.md` entries still resolve the same functions.

## 9. What Did Not Go Smoothly

The first neighboring REML test invocation reached a missing
`StableRNGs` dependency under the root project. A separate environment
resolved from `test/Project.toml` supplies the test dependencies.

## 10. Known Residuals

The serial full suite and full core suite remain unverified.

## 11. Team Learning

Memory receipt: The `GLLVM.jl` LOAD-FIRST manifest and
`gllvm-numerics-and-parity-decisions` note informed the fixed-ratio
comparison against a named R commit. Translating the response within
the fixed-effect space isolates cancellation while keeping the profiled
likelihood and its covariance score invariant.

Golden Set: No existing memory regression applies to this arithmetic path.

## 12. Cross-Product Coverage

The comparison covers complete-data Gaussian ML profiling and the
Gaussian restricted likelihood at the stored gllvmTMB covariance ratios.
It does NOT cover binary REML, priors, masks, or interval coverage.

Rose verdict (self-audit) PASS WITH NOTES for the checked Gaussian profile.
