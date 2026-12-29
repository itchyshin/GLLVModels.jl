# Fresh Gaussian point predictions

## 1. Goal

Predict from the ordinary Gaussian formula fit on a fresh long table.
Compare population and conditional points on the same rows in native R
and Julia.

## 2. Implemented

The wide intercept fit accepts stacked `newdata`. The retained long fit
uses its fitted predictor schema, including factor contrasts. A fresh
row for a known unit gets that unit's training mode. New units get the
population mean. Use `re_form = :zero` for population predictions
and omit the unit column if it is unavailable.

## 3a. Decisions and Rejected Alternatives

Calculate the fixed part on the supplied predictors and recover modes
from the fitted observation grid. Looking up fitted values directly
would reuse the old predictors. Looking up modes in a table of measured
responses would lose their contribution to missing cells on known units.

## 4. Files Touched

The Julia path is in `src/r_api_gaussian_fresh.jl` with entry points and
schema retention in `src/r_api.jl`. The paired evidence is in
`tools/r_oracle/gaussian_fresh.{R,jl}` and the Julia regression is in
`test/auto/test_gaussian_fresh_prediction.jl`. The guide is in
`docs/src/postfit-tables.md` with links in the README and API reference.

## 5. Checks Run

Both pinned R builds passed the fresh fit and prediction checks. Julia
passed 66 paired assertions, 8 focused regression assertions and all 16
existing training post-fit assertions. The largest fresh point difference
was 7.64e-6. The copied two-layout guide ran in clean R and Julia processes.
The guide's six means matched within 7.41e-6 and the standalone page
rendered locally. The strict Julia preview verified 39 pages, 26
navigation targets and 483 unchanged source inputs. Two updated R
articles were rebuilt and checked on the 369-page pkgdown preview.
The ledger verifies 1,337 scoped cases across 275 of
284 keys.

## 6. Tests of the Tests

One known unit appears twice with the same response and different fresh
covariates. The fixed prediction changes and the mode contribution stays
the same. The masked-response case removes one training measurement
while retaining the unit's estimate from its other responses. A
rank-zero fit can predict without a unit column.

## 7a. Issue Ledger

GP3 adds fresh point coverage for the checked wide and long Gaussian
fits. The open owned keys retain their current assignments.

## 8. Consistency Audit

The independent review checked wide and long formula semantics, fitted
contrasts and conditional mode alignment. The focused checks verified
repeated row identity and legacy response labels. The final integrated
sites and package checks are still required.

## 9. What Did Not Go Smoothly

The earlier R wide predictor probe uses separate slopes by response.
The ordinary Julia long model uses a shared slope. The new comparison
pairs the wide intercept model and the long shared-slope model with
their respective R counterparts.

## 10. Known Residuals

The new methods cover point predictions for the ordinary Gaussian
shared-residual fit with at most one loadings-only unit tier. Wide
predictor formulas, offsets and fresh uncertainty remain open.

## 11. Team Learning

A repeated unit and response with two different covariate values
isolates reuse of the fitted mode from reuse of the fitted mean.

## 12. Cross-Product Coverage

The comparison uses native R/TMB at
`217a2e6b3408e050da44018af4387ef4a8a3dc96` and the response-naming
candidate at `870c1414`.
It does NOT cover the R JuliaCall bridge, structured latent effects,
or standard errors for fresh predictions.
