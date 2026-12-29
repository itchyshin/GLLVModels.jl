# Fitted missing-response reports for NB2

## 1. Goal

Match pinned R's missing-count predictions for ordinary NB2 log-link fits
from wide and long data. Verify the fitted dispersion and measured cell
count separately from the predictions.

## 2. Implemented

Use ordinary `gllvm` with `keep_data = true` to fit and retain NB2 count
tables in either layout. The existing grouped-dispersion fitter estimates
the model. The report uses the retained mask when computing conditional
modes. It maps each unmeasured cell back to the source row and reports its
log mean or expected count.

The retained fit supplies the measured count, fitted degrees of freedom,
and ordinary fitted means and Pearson residuals. `predict_missing` with
the drop policy returns an empty report. The checked NB2 models use one
size per response. An explicit shared-size fit uses one grouped size.

## 3a. Decisions and Rejected Alternatives

The retained formula record now serves Poisson and NB2. The NB2 post-fit
methods convert measured counts for the grouped backend while carrying the
mask through. Missing values never become observed zeros. The older wide
NB2 call with an include policy still returns `NBGroupedFit` and its estimates
are unchanged. Draft #2255 still owns the NB2 optimizer changes.

The shared-size option on the new retained route uses the existing
one-group fitter because it can predict with the fitted mask. This choice
was checked against the direct one-group call in Julia.

## 4. Files Touched

The formula paths are in `src/r_api.jl` and `src/formula.jl`. Count
retention and post-fit reports are in `src/r_api_count_missing.jl`.
The new paired oracle is `tools/r_oracle/nb2_missing_report`. The parity
guide shows both formulas with the existing downloadable NB2 data file.

## 5. Checks Run

274 NB2 paired and native checks passed. The R oracle and naming candidate
produced byte-identical fixtures. The tests checked eight converged R
fits, 355 measured cells, fitted sizes and missing row keys. The largest
absolute likelihood difference was below 5e-9. Missing expected counts
agreed within 4.15e-7. The full fitted grid was also tested on both
scales, with predicted means agreeing within 2.46e-6 per cell.

Both exact examples ran in clean R and Julia sessions. The Julia PATH
contained no R or Rscript. Both layouts counted 238 measured responses,
and their missing expected counts agreed within 2e-7.

The Julia site rendered 39 pages and passed 25 navigation checks. The
downloadable NB2 table matched the source. The unchanged 369-page local
R candidate passed its audit.

R oracle `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

Rank zero and rank one use the same observed cells in wide and shuffled
long fixtures. The comparison checks labels, source rows, model rows,
fitted sizes and counts. The Pearson response is reconstructed directly
using the fitted NB2 variance. The older wide fit agrees exactly with
the retained one. Both engines refuse standard errors for missing NB2
responses under include and drop.

## 7a. Issue Ledger

Added fitting, full-grid prediction and missing-point cases. The two deletion controls
passed. There are 943 scoped cases across 178 of 284 inventory keys.

## 8. Consistency Audit

The retained methods reuse the existing label layout for both count
families. The checked R rule reports the same number of free parameters as
the native Julia fit on these routes. All 206 Poisson regressions passed.
The full Julia core and package suites remain open.

## 9. What Did Not Go Smoothly

The shared-size native NB2 fit lacks a masked post-fit predictor on this
route. The retained formula therefore uses the existing grouped predictor
with one size when callers explicitly request shared dispersion.

The first full-grid count check applied a 6e-6 absolute limit to the norm
of the difference across 360 cells. The greatest single difference was
2.46e-6. The corrected comparison applies the same absolute limit per
cell after matching the row keys.


## 10. Known Residuals

The checked R scope is unweighted ordinary NB2 with separate sizes and
response intercepts, at ranks zero and one. The shared-size results have
Julia-only evidence. The next native NB1 pilot passed 32 checks,
with missing expected counts agreeing within 5.92e-8.

## 11. Team Learning

Compare fitted dispersion independently of the expected count. Distinct
dispersion choices can give similar conditional point estimates while
producing different likelihoods and residuals.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: both layouts and response policies, both ranks, distinct
sizes, a single shared size, measured zeros and fully unmeasured units.

## 12. Cross-Product Coverage

Checked ordinary NB2 masked points and Pearson residual calculation.
Both R and Julia report the missing-response point estimates on the
requested scale.

`does NOT cover`

Weighted or structured NB2, integrated higher-rank fits, uncertainty
intervals, or retained reports for NB1.
