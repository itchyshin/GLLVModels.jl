# Gaussian response coefficients with missing measurements

## 1. Goal

Fit the same observed Gaussian measurements through Julia and
pinned R when response-column coefficients vary by predictor
and some measurements are missing.

## 2. Implemented

Ordinary `gllvm` accepts `miss_control(response = "drop")` and
`miss_control(response = "include")` for the checked response
coefficient formulas. Numeric coefficient predictors can vary
between responses from the same unit. The output includes
conditional fitted values, the observed training frame, and
the fitted fixed-effect design.

## 3a. Decisions and Rejected Alternatives

Each response uses a projection of its own observed coefficient
design. The part orthogonal to that design contributes independent
Gaussian noise. A common design keeps the cheaper shared
factorization. The numerical fit uses response and unit order.
The public fitted values keep the caller's row order.

## 4. Files Touched

The response coefficient fitter, design builder and likelihood
projection now handle observed and retained rows. The paired
fixtures are `tools/r_oracle/response_coefficient_missing.R`,
`tools/r_oracle/response_coefficient_missing.jl`, and
`tools/r_oracle/response_slope_missing.jl`. The ordinary API help
and paired guide describe the missing-data options.

## 5. Checks Run

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia used base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
All 80 long and 10 wide coefficient checks, 10 slope checks and
219 prior checks passed. The maximum difference in the long and
wide coefficient fitted-value comparisons was 1.15e-8. Both
exact tutorials ran and rendered, with a maximum paired
difference of 3.26e-13. The Julia site verified eight source
hashes, 39 pages and 25 navigation targets. The API links to
the new missing-measurements guide, and the existing R pkgdown
missing-control help was checked.

## 6. Tests of the Tests

The long inputs are reversed before fitting. The tests compare
conditional fitted values by response and unit, then check their
order separately. The fixed design check uses R's public model
matrix on the observed rows. A physically shortened input gives
the same likelihood as explicitly dropping missing cells.

## 7a. Issue Ledger

Nine new scoped cases bring the ledger to 308 cases on 75 of
284 pinned entries. They cover the fitting routes, missing
control, fitted values and observed-row extractors.

## 8. Consistency Audit

Both engines count 267 observed responses. Drop gives 267
fitted values. Include gives 288 fitted values, with finite
conditional estimates at the 21 missing measurements. The
observed model frame and fixed design contain 267 rows under
either option.

## 9. What Did Not Go Smoothly

The first run exposed a Julia scoping collision while saving
conditional scores. A subsequent check caught a difference in
the last few bits of an older covariance comparison across
row layouts. A consistent numerical row order restored that
comparison while preserving the order of the public output.

## 10. Known Residuals

The matching output is for Gaussian response coefficients and
training rows. Fresh-data prediction, uncertainty, diagnostic
residual types and additional coefficient sources require their
own checks. The pinned forecast probe distinguishes conditional
training predictions from fixed-only fresh predictions.

## 11. Team Learning

Check observed rows and returned rows independently in any fit
with masking. Then compare by recorded response and unit before
interpreting numerical drift. The DRM lane received the
measured-row and conditional-fitted-value checks.

Memory receipt: D-392. Golden Set: response-specific predictors,
drop and include, long and wide row order, and missing
measurements with finite conditional fits.

## 12. Cross-Product Coverage

The checked cases cover full Gaussian IID and fixed-kernel
coefficients and a long slope-only response kernel.

`does NOT cover`

Fresh-data inference, other families, missing-predictor
imputation, or the final package acceptance gates.
