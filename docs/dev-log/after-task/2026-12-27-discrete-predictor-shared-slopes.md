# Shared response slopes with discrete predictor imputation

## 1. Goal

Fit a common covariate slope across Gaussian responses when one
predictor is missing and modeled as ordered or unordered. Match the
pinned R long-data formula through ordinary Julia `gllvm`.

## 2. Implemented

In long data, bare `z` uses one slope across responses and
`(0 + response):w` uses a separate `w` slope for each response.
The finite-state objective uses one estimated coordinate for each
shared slope. The fitted slope matrix repeats that coordinate for
each response so existing readers can use the same matrix layout.

## 3a. Decisions and Rejected Alternatives

R uses separate slopes for bare covariates in the checked wide
formula. The guide keeps that wide example beside its equivalent
long interaction. It shows the shared and mixed formulas in long
data, where the R syntax was verified.

## 4. Files Touched

The slope layout is in `src/missing_predictor_discrete.jl`.
The formula dispatch is in `src/r_api_imputed.jl`. The paired guide
and README introduce the checked formulas, and the API reference
renders the native `shared_slopes` keyword. The receipt scripts
are `tools/r_oracle/discrete_predictor_shared_slopes.R` and `.jl`.

## 5. Checks Run

All 180 paired assertions and three slope-layout checks passed.
The 1,360 previous discrete formula checks, 104 native discrete
checks and 468 Gaussian imputation checks passed. The pinned and
naming-candidate R fixtures matched byte for byte. Both languages
ran the exact shared, mixed and separate-slope guide blocks in clean
processes. The Julia guide ran with neither R nor Rscript on PATH.

The local Julia site rendered 39 pages and verified 25 navigation targets.
Both formula blocks and the reference keyword render. The local R
naming-candidate site passed the existing source and 369-page audit.

R oracle `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The tests check one shared coordinate and separate coordinates directly.
Paired fits compare the maximized likelihood, the fitted slopes,
the measured response count and the conditional predictor results.
Shuffling the long rows exercises the unit keys. Dropping or retaining
unmeasured responses exercises both fitted unit grids.

## 7a. Issue Ledger

Two scoped cases extend the ordinary fit evidence. The ledger has
930 cases covering 177 of 284 pinned keys. Both deletion controls passed.

## 8. Consistency Audit

Existing calls without a shared slope use the same parameter layout.
The local edit and the exact head of draft PR #2217 merged cleanly in
a scratch comparison. The focused edit passed review for this scope.
The full core and package suites remain open.

## 9. What Did Not Go Smoothly

The wide and long formulas needed separate fixtures because a bare
covariate changes the number of slopes between those layouts.

## 10. Known Residuals

Shared slopes have paired evidence for the checked long formulas,
one discrete missing predictor and fixed-effect Gaussian responses.
Missing-response prediction and its uncertainty routes have separate
parity rows.

## 11. Team Learning

Count estimated slope coordinates before comparing expanded coefficient
tables. Repeated estimates in a table can represent one fitted parameter.

Memory receipt: D-392 and the ordinary Julia workflow decision.
Golden Set: shared and mixed slopes, ordered and unordered predictors,
complete data and two response-mask policies.

## 12. Cross-Product Coverage

This work covers the checked long shared and mixed formulas and their
ordinary Julia native fitter, alongside the existing separate-slope
wide example.

`does NOT cover`

Additional shared-slope formula syntax, latent effects with a missing
discrete predictor, or calibrated imputation uncertainty.
