# Wald inference from saved Poisson quadrature data

## 1. Goal

Read ordinary standard errors and fixed-effect Wald intervals from
the fitted Poisson quadrature model without resupplying the counts.

## 2. Implemented

`confint(fit)` and `standard_errors(fit)` use the saved response
matrix and mask. They apply the existing fitted quadrature information.

## 3a. Decisions and Rejected Alternatives

The saved-data route supplies native Wald inference. The explicit
response-matrix call remains available for profile and bootstrap
methods. On the checked R fits, delayed standard errors restore the
same Wald intervals as computing them when fitting.

## 4. Files Touched

The ordinary methods are in `src/r_api.jl`. The confidence-interval
guide and README point to the paired calls. The R and Julia oracle
scripts record the fixed-effect comparisons.

## 5. Checks Run

Both R builds returned byte-identical tables. Their deferred and
immediate reports agree exactly. All 33 focused Julia checks and
122 existing bridge checks passed. The largest endpoint gap against
pinned R was 2.69e-6 and the largest standard-error gap was 2.71e-7.
The guide rendered with both language examples.

## 6. Tests of the Tests

The live Julia route previously refused `confint(fit)` on this fit.
The masked fixture contains two missing cells and one fully
unmeasured unit. Pinned R refuses Wald bounds before its delayed
standard-error calculation and returns them afterwards.

## 7a. Issue Ledger

This extends the ordinary confidence-interval and standard-error
rows. The nested quadrature variance-profile draft stays separate.

## 8. Consistency Audit

The ordinary and explicit-data Julia intervals match. The comparison
verifies fitted estimates, standard errors and the 90% interval
endpoints separately. The coefficient selector preserves its order,
and reading the fitted curvature leaves the point estimate intact.

## 9. What Did Not Go Smoothly

The explicit-data method already knew how to restore the fitted
quadrature objective. The ordinary call lacked a route to those inputs.

## 10. Known Residuals

The integrated package and sites still await the nine assigned API keys.

## 11. Team Learning

Compare deferred and immediate uncertainty at the same fitted
parameters, and verify the fit separately from either interval table.

## 12. Cross-Product Coverage

This covers rank-one Poisson quadrature with complete and masked
responses. It does NOT cover nested quadrature or calibration of the
resulting intervals.
