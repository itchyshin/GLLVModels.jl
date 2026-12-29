# Wald standard errors on wide Gaussian training rows

## 1. Goal

Match native R training prediction standard errors for the ordinary
wide Gaussian formula in both fitted missing-response policies.

## 2. Implemented

Use `se_fit = true` with `predict` or `fitted` to return training
estimates and fixed-predictor standard errors. The native result uses
two response-by-unit matrices. With `format = :r_table`, the result
contains the fitted unit column, `trait`, `est` and `se.fit` in R's
response-fast order.

## 3a. Decisions and Rejected Alternatives

Reuse the retained long covariance projection for wide fits. The
standard errors hold unit effects fixed. The requested R table
applies the saved response policy to the fitted keys and both values.
The ordinary point calls continue to use their existing layout.

## 4. Files Touched

The wide entry points are in `src/r_api.jl` and the shared covariance
and report methods are in `src/r_api_gaussian_fresh.jl`.
The paired oracle is `tools/r_oracle/gaussian_wide_training_se.{R,jl}`
and the package check is `test/auto/test_gaussian_wide_training_se.jl`.
The paired guide is in `docs/src/postfit-tables.md`.

## 5. Checks Run

Both R builds returned the same four reference tables across
ranks zero and one. Both response policies scored 176 measurements.
Include returned 180 predictions and drop returned 176. All 108 paired,
seven package, 806 retained-long and 66 fresh prediction checks passed.
The largest wide standard error gap was 4.37e-7. The copied example
matched all 180 keys, with a largest SE difference of 5.11e-8, and
both wide calls rendered in the standalone preview.

## 6. Tests of the Tests

The oracle reverses input units and compares the exact output keys.
One unit is completely unmeasured. The R oracle projects the fixed
covariance directly over each design row and checks that both
conditioning options report the same standard errors.

## 7a. Issue Ledger

GP3 gains the checked ordinary wide training standard error and
fitted fields.

## 8. Consistency Audit

The no-SE checks cover the native point matrix and the existing
R Julia-engine table. Both SE layouts reuse those point estimates
on their respective row grids.

## 9. What Did Not Go Smoothly

The initial R inspection converted the grouping factor to integer
codes when locating an unmeasured unit. The oracle uses the actual
unit label and checks all original keys before comparing values.

## 10. Known Residuals

The implementation covers wide Gaussian training points with a
shared residual and at most one ordinary unit latent tier.
Both languages refuse fresh-data standard errors in this route.
The comparison pairs explicit missing-response policies. With an
omitted policy, native Julia keeps the wide grid and R defaults to drop.
The opt-in keyed table requires distinct output column names.

## 11. Team Learning

For a wide fit, confirm the observation keys before comparing
standard error arrays. A fitted factor code can select a different
unit after the missing rows are dropped.

## 12. Cross-Product Coverage

This comparison covers native R/TMB at `217a2e6b3408e050da44018af4387ef4a8a3dc96`
and response naming at `870c1414`. It does NOT cover JuliaCall
uncertainty calculations, structured covariance or mode uncertainty.
