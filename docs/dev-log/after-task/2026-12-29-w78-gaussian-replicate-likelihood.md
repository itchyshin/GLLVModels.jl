# Wave 78 Gaussian replicate likelihood

## 1. Goal

Recover the exact Gaussian ML likelihood when replicated observations differ
by much less than their shared source variation. Use the corrected objective
to check the ML and REML comparison in [#1280](https://github.com/itchyshin/GLLVModels.jl/issues/1280).

## 2. Implemented

`fit_gaussian_sources` factors the covariance of normalized group means and
adds the independent within-group residual contrast term. The split preserves
the determinant, Gaussian constant, response count and free parameter count.
The fixed-effect design still enters cell by cell, including slopes that vary
within a group.

## 3a. Decisions and Rejected Alternatives

Group observations only when the rows of every source projection agree.
Adding a ridge would change the fitted likelihood. Choosing a numerical
threshold for similar rows could make a difference between source rows
disappear. Exact equality also admits arbitrary projection coefficients.

## 4. Files Touched

- `src/source_fit.jl`
- `test/auto/test_w78_gaussian_replicate_likelihood.jl`
- `docs/dev-log/check-log.d/2026-12-29-w78-gaussian-replicate-likelihood.md`
- `docs/dev-log/after-task/2026-12-29-w78-gaussian-replicate-likelihood.md`

## 5. Checks Run

Julia 1.13.5 passed 3,228 focused assertions, including all 27 new assertions
and 2,888 file-assignment checks. Aqua and JET passed 11 assertions. The
Julia 1.10.12 run on Totoro passed 3,504 affected-route assertions before
the signed-zero edge case was added. Each focused run retained one existing
skip for the exact-zero prior adapter.

On the single-trait paired fixture, Julia matched base R's ML and restricted
likelihoods within `1e-10` at three residual scales. On the two-trait
replicated fixture, compiled gllvmTMB 0.8.0 matched the exact ML and REML optima
within `2e-14`. Julia matched the same pinned log likelihoods within `1e-8`.
The check-log entry gives the model, constants and timings.

## 6. Tests of the Tests

On `44c8331`, the near-noiseless tests had six failed likelihood assertions
and the public fit raised an invalid-covariance error. The dense value,
gradient and Hessian tests at ordinary scale already agreed with the baseline.

## 7a. Issue Ledger

This advances the exact Gaussian validation in #1280. The binary and
prior-plus-REML validation in that issue remains open. The existing PRs for
#2291, #2281, #2116 and #1750 already touched their engine routes.

## 8. Consistency Audit

The source fitter, formula and bridge callers share the same marginal
objective. Fixed noise, estimated noise and the covariance-prior routes still
use the same optimizer parameter order. The shared check log and phase
snapshot are pinned, so this wave has its own check-log entry.

## 9. What Did Not Go Smoothly

The local R libraries mixed packages compiled for R 4.5 and 4.6. The compiled
comparison used the working R 4.6.1 installation on Totoro.
The report structure check passed. The repository-wide validator stopped on a
pre-existing syntax error in `.unlazy/totoro-t4-p6-grid/GATES.md`.

## 10. Known Residuals

The numerical fix removes the singular directions created by repeat
observations. A group-mean covariance can still be nearly singular for other
reasons. The complete core and `Pkg.test()` suites remain unverified in this
wave. The changes are carried locally on `codex/w78-gllvmodels-jl-parity`.

## 11. Team Learning

Memory receipt: Used the GLLVM project manifest, numerics and parity dossier,
and Wave 74's response-translation check. For replicated sources check the
between and within likelihood contributions separately before changing the
optimization.

Golden Set: outside this wave.

## 12. Cross-Product Coverage

Covers complete Gaussian fixed-source likelihoods, including repeated
observations with common source rows and a within-group fixed slope.
It does NOT cover a new public structured REML fit, binary REML, calibrated
intervals or masked responses.

Rose verdict: PASS WITH NOTES for the local fix and its focused evidence.
