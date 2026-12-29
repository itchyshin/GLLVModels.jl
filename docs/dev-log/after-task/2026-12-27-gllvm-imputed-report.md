# Gaussian predictor imputation through ordinary gllvm

## 1. Goal

Fit the same Gaussian shared-slope model in R and Julia from wide and long
data. Give Julia users the fitted unit labels and uncertainty reported by
R for the missing predictor.

## 2. Implemented

Ordinary Julia `gllvm` accepts `responses(a, b) ~ 1 + mi(x)` in wide data
and `value ~ 0 + response + mi(x)` in long data. Both formulas use an
intercept-only Gaussian model for `x` and zero latent factors for the
responses. The fit retains the observed predictor flags, unit labels,
conditional estimates and standard errors. Ordinary `imputed(fit)`
selects missing rows by default and can return all fitted units.

## 3a. Decisions and Rejected Alternatives

A standard error for an imputed value includes conditional variance and
uncertainty in the fitted parameters. The formula route adds the latter
through the gradient of the conditional mode and the inverse observed
information. The existing Julia matrix call keeps its plug-in
conditional standard deviation. No existing default changed.

## 4. Files Touched

The public formula route lives in `src/r_api.jl` and
`src/r_api_imputed.jl`. The existing Gaussian FIML fitter accepts rank
zero, with a regression in `test/test_missing_predictor_fiml.jl`.
`tools/r_oracle/gaussian_imputed.R` and `.jl` drive the paired tests.
The main guide and README describe the public calls.

## 5. Checks Run

Both R libraries produced the same 25 fixtures. The Julia oracle passed
468 checks and the native Gaussian FIML tests passed 78. Across the
complete and masked pilots, absolute likelihood gaps were at most
1.28e-9. The largest differences in imputed values and standard errors
were 2.56e-6 and 8.76e-7. Both halves of the paired guide ran from clean
sessions, with R and Rscript absent from the Julia search path.

The local Julia build rendered 39 pages. All 25 navigation targets
passed, and the rendered guide and help contain both formulas and
the ordinary `imputed` call. The fresh install used by the R site
also produced the same 25 fixtures. A separate constructor check
passed 32 comparisons of the Gaussian formula fields and argument
errors.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

One unit has no measured responses. The drop policy removes it and the
include policy retains it. Another unit has one measured response and a
missing predictor. The standard error calculation uses only the observed
response at that unit. The tests also shuffle wide and long input,
distinguish observed from imputed values, and exercise both ways to
omit standard errors.

## 7a. Issue Ledger

Four cases add scoped evidence, including three previously untested keys.
The inventory has 889 cases across 173 of 284 keys. Both deletion
controls passed.

## 8. Consistency Audit

At the R fitted coordinates, conditional variance plus propagated
parameter variance matches the reported squared standard errors within
5e-13. The comparisons also check the likelihood and the two imputation
quantities after independent refits. Row numbers in the report count
fitted units, and `level_id` carries the unit label used for joins.

## 9. What Did Not Go Smoothly

The complete long table originally reached Optim with a missing-capable
array type even though no cells were missing. The long-table adapter now
passes a numeric matrix when all measured values are present. A second
probe caught a wide row-order difference and verified the fix on
shuffled input.

## 10. Known Residuals

The paired evidence covers one continuous predictor with a shared slope
and an intercept-only predictor model. The constructor check covers bare Gaussian covariates. Discrete predictors, grouped predictors, additional response structures
and the full Julia test suite remain open.

## 11. Team Learning

Compare reported uncertainty at identical fitted coordinates before
attributing discrepancies to optimization. A likelihood can match and
the conditional mode can match while the two standard errors refer to
different quantities.

Memory receipt: D-392 and the ordinary Julia workflow decision.
Golden Set: six Gaussian fits checked through ordinary Julia and R.

## 12. Cross-Product Coverage

The tested formula returns a Gaussian marginal likelihood and fitted
predictor report in wide and long data.

`does NOT cover`

Multiple, discrete, grouped or correlated predictors, latent response
ranks above zero, or inference for other fitted quantities.
