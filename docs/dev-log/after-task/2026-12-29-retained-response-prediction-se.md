# Training prediction standard errors for retained non-Gaussian fits

## 1. Goal

Compare ordinary retained prediction standard errors with pinned R on
both scales. Cover Poisson, Bernoulli, grouped Binomial, NB1, NB2, Beta
and Gamma.

## 2. Implemented

Use `se_fit = true` with `predict` or `fitted` on the ordinary retained
Laplace fit. The default result gives estimate and standard error
matrices. The R-format table uses the fitted row keys, estimates and
`se.fit`. Both conditioning selectors are available.

## 3a. Decisions and Rejected Alternatives

Use the fixed intercept covariance on the working scale. On the
response scale, apply the fitted link derivative with the unit
effects held fixed. The grouped Binomial trial totals inform the
covariance while the returned prediction is a probability.

## 4. Files Touched

The methods are in `src/r_api_count_missing.jl`. The paired oracle is
`tools/r_oracle/retained_response_prediction_se.{R,jl}`, and the package
test is `test/auto/test_retained_response_prediction_se.jl`.
The guide runs the grouped Binomial fit in both layouts.

## 5. Checks Run

The two R builds produced 34 identical tables from 17 actual fits.
The oracle checks estimates and standard errors on both scales,
under both random-effect selections. The measured binomial rows
number 353 for grouped trials and 355 for Bernoulli responses.
The include reports also carry unmeasured positions.
All 663 paired and eleven package checks passed. The maximum paired
SE difference was 4.13e-6. The copied grouped Binomial guide matched
all 353 keys, and the largest guide SE difference was 6.88e-9.

## 6. Tests of the Tests

The R oracle projects the covariance from the actual `sd_report`
and checks the response link derivative independently. Both scale
comparisons use the original unit and response keys. The alias and
fresh-data refusals have their own checks.

## 7a. Issue Ledger

The ordinary retained prediction and fitted keys gain training
Wald standard errors for the checked families and layouts.

## 8. Consistency Audit

The SE path uses the fitted covariance and the existing point
predictor. On the checked log and logit links the derivative is
computed from the reported mean. Both tables and matrices follow
their established row conventions.

## 9. What Did Not Go Smoothly

The first Poisson probe used the scalar fixture's outcome name.
The saved Poisson panel names its outcome `count`. The corrected
replay uses the actual column in its formula.

## 10. Known Residuals

The checked route uses ordinary retained Laplace fits on their
default links. Active weights, loading penalties and offsets are
outside this SE route. Fresh-data standard errors remain unavailable. The separate Poisson
probe confirms that pinned R treats a weight of 1 + 1e-10 as inactive.
Julia's retained SE route requires unweighted fits.

## 11. Team Learning

Binomial trial totals can change the fitted covariance while the
reported mean stays on a probability scale. A comparison of means
alone cannot verify the trial handling.

## 12. Cross-Product Coverage

The native R/TMB source pin is `217a2e6b3408e050da44018af4387ef4a8a3dc96`
and the response-naming build is `870c1414`. It does NOT cover
JuliaCall, variational fits or modes' sampling uncertainty.
