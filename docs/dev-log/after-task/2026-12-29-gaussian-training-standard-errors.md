# Wald standard errors on retained Gaussian training rows

## 1. Goal

Verify the pinned R training prediction standard error on ordinary long
Gaussian formula fits. Exercise rank zero, a whole unmeasured unit, and
both response-missingness policies.

## 2. Implemented

Julia's `se_fit = true` gives one standard error on each reported
training row. The R spelling `var"se.fit"` is also accepted. The
estimate and standard error vectors are available through `fitted`.
The optional errors follow the same row keys and missingness policy
as the fitted values.

## 3a. Decisions and Rejected Alternatives

Project the fixed-effect block of the inverse full fitted information
through the free fixed predictor columns. Hold conditional modes fixed
for this calculation. At rank zero, population and conditional means
share one evaluation of the fixed predictor.

## 4. Files Touched

The long-fit methods are in `src/r_api_gaussian_fresh.jl`. The paired
oracles are `tools/r_oracle/gaussian_retained_training_se.{R,jl}`.
The package regression is `test/auto/test_gaussian_retained_training.jl`
and the worked calls are in `docs/src/postfit-tables.md`.

## 5. Checks Run

Both R builds produced identical point and standard error tables at
ranks zero and one. Both fitted policies measure 176 responses.
Include returns 180 rows and gives the entirely unmeasured unit its
three fixed means. Drop returns the 176 measured rows.
Both R builds reject a request for fresh standard errors. Julia passed
806 paired assertions, 18 package regressions and 36 existing point
checks. The largest paired standard error gap was 2.38e-7. The copied
tutorials matched all 180 keys and their standard errors within 5.11e-8.
The standalone tutorial rendered. The ledger records 1,341 scoped cases
across 275 of 284 keys.

## 6. Tests of the Tests

The R oracle reconstructs each standard error with the fitted TMB
fixed-effect block and the original design. The Julia oracle constructs
each design row from its response label and site predictor. A pinned
middle coefficient checks that the skipped design column does not
shift the other coordinates.

## 7a. Issue Ledger

GP3 gains retained long Gaussian training standard errors on the
checked rank-zero and rank-one fits.

## 8. Consistency Audit

Independent review traced the free-coefficient order through both
Julia information paths. One row permutation and one fitted mask
control the point, standard error and label outputs.

## 9. What Did Not Go Smoothly

The first rank-zero run exposed last-bit differences between two
equivalent fixed-mean calculations. The no-latent training route now
uses the same calculation for both calls.

## 10. Known Residuals

Julia computes covariance on request. Pinned R needs its stored
TMB report. This work covers the ordinary retained long Gaussian
formula route. Structured and wide report surfaces keep their
existing behavior.

## 11. Team Learning

A missing unit is useful for checking numerical alignment. The row
count can match even when its returned error comes from another unit.

## 12. Cross-Product Coverage

This covers native R/TMB at `217a2e6b3408e050da44018af4387ef4a8a3dc96`
and the local naming build at `870c1414`. It does NOT cover fresh
prediction standard errors, uncertainty in unit modes, or JuliaCall.
