# Ordered and unordered missing predictors in Gaussian formulas

## 1. Goal

Fit the checked R Gaussian formulas with an ordered or unordered
missing predictor through ordinary Julia `gllvm` in long and wide data.

## 2. Implemented

Julia exports `categorical()` and `cumulative_logit()` as missing-predictor
family tags for `impute_model`. The formula fit uses the existing
finite-state likelihood and can include complete unit covariates in
the predictor model. The outcome model has a separate intercept per response and a
category effect shared across responses. It can also fit a separate
slope per response for a complete unit-level covariate.

The fitted table reports a one-based modal category for an unordered
predictor and a conditional expected score for an ordered predictor.
The table retains observed values on request and reports
`discrete_no_se` for both kinds of discrete summary.

## 3a. Decisions and Rejected Alternatives

Each fitted response column uses the same predictor state for a unit.
The fit integrates that state jointly across its measured responses.
A bare covariate in the wide outcome formula gives separate slopes.
The long equivalent uses `(0 + response):z`.
The policy controls whether a unit without measured outcomes stays
in the predictor likelihood. Both policies count only measured
responses. The continuous Gaussian imputation method keeps its
existing defaults and likelihood.

## 4. Files Touched

The formula dispatch, reports and constructors are in
`src/r_api_imputed.jl`. The impute-model help is in `src/miss_control.jl`.
The API reference, README and paired guide show the ordinary calls.
The two `tools/r_oracle/discrete_predictor_imputation` scripts compare
the current R and Julia fits.

## 5. Checks Run

The 1360 paired assertions verify likelihoods, fitted unit positions,
posterior probabilities, observed categories and imputation summaries.
Both R libraries produced byte-identical round-trip fixtures. The 104
existing native discrete tests and 468 ordinary Gaussian regression
checks passed. Both guide families ran in both formats in clean
processes. The Julia guide had neither R nor Rscript on PATH.

The local Julia site rendered 39 pages. Its navigation audit verified 25
linked pages. The rendered guide includes the matched formulas and family references. The
unchanged local R naming-candidate site passed its source and page
audit across 369 rendered pages.

R oracle `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The mask case has one partially measured unit and two entirely
unmeasured units. One entirely unmeasured unit has a measured
predictor. The other lacks both. Both policies count 115 measured
outcomes. Include retains two extra units on the imputation grid
and changes the likelihood. Tests compare the posterior probabilities
before comparing their modal or expected-score summaries. The slope
fixtures check fitted slopes and state probabilities separately. Numeric
category codes give the same fits as the checked factor inputs.

## 7a. Issue Ledger

Eight scoped cases cover the constructors, formula fitting,
the imputation table and measured response counts. There are 928 cases
across 177 of 284 pinned keys. Both deletion controls passed.

## 8. Consistency Audit

The existing matrix API and Gaussian formula imputation both passed
their regressions. The scoped help addition merges cleanly in a
scratch comparison against the exact head of PR #2180. That PR's
policy and Gaussian constructor changes remain on its own branch.

## 9. What Did Not Go Smoothly

A numeric CSV reader turned the posterior fixture's unit label
`"5"` into `"5.0"`. The comparisons now read unit identifiers as
text and parse only numeric fields. Likelihood and probability
tolerances stayed the same.

## 10. Known Residuals

The ordinary Julia route covers the checked response-specific slopes.
Pinned R fits a shared response slope when `z` is bare in a long
formula. That Julia route remains open.

## 11. Team Learning

Keep the measured response count, the predictor unit grid and the
contrast coding separate when comparing discrete imputation.

Memory receipt: D-392 and the ordinary Julia workflow decision.
Golden Set: two discrete predictors, both formula layouts, complete
data and the overlapping response mask under both policies.

## 12. Cross-Product Coverage

The checked scope is one missing discrete predictor for Gaussian
responses with shared category effects and no latent random effects.

`does NOT cover`

Shared response-side slopes, additional imputation models or calibrated
imputation uncertainty.
