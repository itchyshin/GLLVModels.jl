# Point prediction for Gaussian response coefficients

## 1. Goal

Match pinned R's training and fresh-data prediction contracts
for the ordinary Gaussian response coefficient fitting routes.

## 2. Implemented

Ordinary Julia `predict` now returns keyed training estimates
for IID, dense-kernel and slope-only response coefficient fits.
The training default includes fitted coefficient effects.
Fresh predictions use the fixed design stored by the fit and
keep the supplied input columns and row positions.

## 3a. Decisions and Rejected Alternatives

Julia's `re_form = :zero` selects fixed-effect predictions,
corresponding to R's `re_form = ~0`. On fresh data, requesting
all effects produces a warning and returns fixed-effect
predictions, as pinned R does on these models. Rows with
missing fixed predictors keep a missing estimate. The stored
schema supplies contrast levels even when the prediction data
contains a single nonbaseline level.

## 4. Files Touched

The fitted response coefficient record now retains the applied
fixed design and its training means. The public prediction
methods are in `src/r_api_response_kernel_predict.jl`.
The paired fixtures, native regression, API link and tutorial
exercise the ordinary calls.

## 5. Checks Run

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia used base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
All 153 paired, five new native and 158 prior checks passed.
The largest checked point difference in the six primary fits
was 7.26e-7. Both exact tutorial examples ran and rendered,
with a maximum difference of 9.83e-9. The Julia site verified
seven source hashes, 39 pages and 25 navigation targets. The
rendered prediction link and the existing R pkgdown reference
were checked.

## 6. Tests of the Tests

The fresh grids include unseen units and a missing predictor.
One grid contains only a nonbaseline pathway. Rebuilding the
factor coding on that grid would change its predictions.
Missing columns and unseen levels are checked separately from
missing predictor values.

## 7a. Issue Ledger

The ledger records 313 scoped cases across 75 of 284 pinned
entries. The five new cases cover training predictions, fresh
predictions, contrast coding, missing predictors and the
prediction uncertainty refusal on point fits.

## 8. Consistency Audit

Conditional training output follows the same fitted row order.
The default fresh prediction and the explicit fixed-only fresh
prediction agree on both engines. Only the default emits the
fallback warning. Julia returns the same Gaussian estimates
on the link and response scales.

## 9. What Did Not Go Smoothly

The first prediction check treated the tolerance as an aggregate
vector norm. Applying the stated tolerance to each measured row
and recording the largest error resolved the comparison.
The bundled regression also exposed a shared global name in
the test scripts. The new paired checks now run in their own
module.

## 10. Known Residuals

The public route provides point predictions. Training uncertainty
from a fitted covariance and further response coefficient sources
remain open. The next pinned Gaussian diagnostic reference covers
normal and uniform residual scales, row selection and retained
missing observations.

## 11. Team Learning

Compare a fresh factor grid that omits the training baseline
before judging numerical prediction differences. The DRM lane
received the contrast and warning checks.

Memory receipt: D-392. Golden Set: conditional and fixed training
outputs, nonbaseline metadata, unseen units, missing predictor
positions and fresh fallback warnings.

## 12. Cross-Product Coverage

The current prediction evidence covers the tested IID,
dense-kernel and slope-only Gaussian response coefficient fits.

`does NOT cover`

Prediction uncertainty, simulation-rank diagnostics, additional
response families or broader package acceptance.
