# Multinomial fixed-effect estimates and covariance

## 1. Goal

Expose coefficients, covariance and standard errors for the ordinary Julia
multinomial formula fit, using the pinned R fixed-effect report as the reference.

## 2. Implemented

`coef(fit)` returns the named baseline-category contrasts. `vcov(fit)`
returns their covariance with the coefficient order on both axes.
`vcov(fit; corr = true)` returns the corresponding correlations.
`stderror(fit)` gives the named square roots of the covariance diagonal.

## 3a. Decisions and Rejected Alternatives

The R order puts the intercept contrasts first and groups all category
contrasts inside each predictor column. Julia stores the native
contrast-major slopes internally and permutes coefficients and both
covariance axes together before reporting. The covariance uses the
observed information for the measured categorical outcomes at the fit.
The matrix workflow keeps its existing behavior.

Julia formula fits compute this covariance by default. A fit with
`se = false` still reports its coefficients. `standard_errors(fit)`
attaches the covariance at the stored solution without refitting.

## 4. Files Touched

The implementation and method help are in `src/r_api_multinomial.jl`.
The paired oracles are `tools/r_oracle/multinomial_coefficient_covariance.R`
and `.jl`. The paired guide and README cover the formula outputs.

## 5. Checks Run

The final R and Julia fixture comparison passed 325 assertions.
All 30 numeric reference tables from pinned and candidate R agreed
after aligning the response-column name in the labels.
The ordinary formula and native matrix regressions passed 251 and
65 checks. Both exact guide examples ran from clean sessions.

The rebuilt local Julia site rendered 39 pages and passed 25 navigation
targets. The paired guide shows coefficients, correlations and restored
standard errors. The API page includes the coefficient and covariance
help. The R naming-candidate reference pages for these methods were also checked.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The fixtures check both covariance axes and the estimate order under
the default and an alternate baseline. The predictor designs are
intercept only, two numeric columns, and a numeric plus categorical
column. Both missing-response policies check that covariance excludes
the unmeasured outcome. Restoration after `se = false` preserves the
coefficients and predictions.

## 7a. Issue Ledger

Four scoped cases record the estimates, covariance, correlation and
restored standard errors. The inventory has 901 cases across 175 of 284 pinned keys. Both
deletion controls passed.

## 8. Consistency Audit

An independent softmax information calculation at the R estimate
matched its fixed-effect covariance within 5.18e-9. The paired
fixtures verify the public covariance at the separately optimized
Julia estimate and compare the named output with pinned R.

## 9. What Did Not Go Smoothly

A one-predictor fixture has the same slope order in R and Julia.
The second numeric predictor and the categorical predictor distinguish
the two orders. The report therefore applies the same explicit
permutation to the estimates and covariance axes. The intercept-only
check also caught an empty design being passed into prediction. The
formula wrapper now omits the design on this route.

## 10. Known Residuals

The verified route covers unweighted fixed effects. The next R weight
fixtures verify that nonunit values on later contrast rows can disable
likelihood reporting even when all effective weights are one.
Different anchor weights change estimates. Those fits and their
reporting rules remain open in Julia.

## 11. Team Learning

Use at least two predictor columns and three categories to test
coefficient order. A single predictor can hide a disagreement in layout.

Memory receipt: D-392 and the ordinary Julia workflow decision.
Golden Set: intercept-only, numeric and categorical fixed designs.

## 12. Cross-Product Coverage

The tests verify the named fixed-effect covariance, correlations and
standard errors on the tested formula routes.

`does NOT cover`

Weighted inference, latent effects, or general confidence-interval
coverage.
