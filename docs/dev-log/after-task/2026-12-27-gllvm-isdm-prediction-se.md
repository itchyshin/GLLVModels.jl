# Integrated-source prediction standard errors

## 1. Goal

Match pinned R's training-row standard errors and fixed-effect
covariance for the checked integrated count and detection fits.

## 2. Implemented

Ordinary `gllvm(...; se = true)` retains the fixed-effect covariance
from the full marginal information. Use `vcov(fit)` for that block
and `corr = true` for its correlations. Ordinary
`predict(fit; se_fit = true)` appends training-row standard errors.
The default point fit and prediction keep their existing results
and skip the covariance calculation.

## 3a. Decisions and Rejected Alternatives

The covariance solve uses all marginal parameters before selecting
the fixed-effect block. Training link standard errors hold the
fitted unit effects fixed. On the response scale, the derivative
uses the corresponding conditional or fixed-only predictor. A
request on new data refuses. If fitted marginal information is
unavailable, prediction warns and retains the point estimates.

## 4. Files Touched

The integrated-source fit and predict methods contain the inference
path. The ordinary fitting help, API reference and paired guide
describe the two explicit options. The oracle is
`tools/r_oracle/isdm_prediction_se.R` and `.jl`.

## 5. Checks Run

The two R libraries produced nine byte-identical tables. The local
candidate passed 80 paired and 545 native assertions. A separate
package overlay combining the exact fit and prediction source files
from drafts #2206 and #2191 passed 86 paired assertions, including
their string options. Both PRs were left untouched.

The largest fixed covariance gap was 3.02e-7 and the largest
correlation gap was 3.85e-6. Prediction standard errors differed by
at most 1.73e-5. Both clean guide sessions matched 180 rows and
360 standard errors within 7.56e-6. Both tutorials rendered.
The local Julia site passed 57 source hashes, 39 pages and 25 navigation targets. The uncertainty guide, Julia help and existing pinned R references also passed.

The R pin is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main is `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The covariance comparison pairs labels on both axes. It checks
rank-zero and rank-one fits and the retained rows after three
measurements are dropped. A fixed-only comparison exercises the
different response derivative. Singular controlled information gives
unavailable standard errors without changing the point estimates.
The point-only and fresh-data refusals are checked separately.

## 7a. Issue Ledger

Two cases bring the ledger to 837 scoped cases across 145 of 284
entries. Another 139 entries have no scoped case. Both inventory
deletion controls passed.

## 8. Consistency Audit

A fit with covariance enabled returns the same point estimate as a
fit with the option omitted. The legacy positional constructor still
builds a point-only fit. The covariance matrix follows the
fitted coefficient order. The paired example teaches the explicit
uncertainty option on both sides.

## 9. What Did Not Go Smoothly

The first separate package run followed a symlink into the original
package entry file. The corrected overlay has a real entry file.
Its test asserts the package path and the presence of the new
covariance field before running any numerical checks.

## 10. Known Residuals

The R source files and the two open drafts remain as measured.
Uncertainty for individual fitted random effects, fresh predictions
and full interval coverage remain outside this scoped result.
The complete package and final two-site checks remain gates on the
full migration.

## 11. Team Learning

Compare the fixed block of the inverse of the full marginal
information. Inverting the fixed block of the information would
condition on the other estimated model parameters. The predictive
delta calculation separately holds the unit modes fixed.

Memory receipt: D-392, the routed GLLVM manifest and the integrated
fit handoff. Golden Set: fixed covariance axes, rank zero and one,
retained observation keys, scale and conditioning, skipped and
unavailable covariance.

## 12. Cross-Product Coverage

The checked integrated-source Poisson and Bernoulli Laplace fits
cover fixed covariance, correlations and training prediction
standard errors on both scales.

`does NOT cover`

Newdata standard errors, uncertainty in the unit modes, integrated
model profile intervals and final package-wide parity.
