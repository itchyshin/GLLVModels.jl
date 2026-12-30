# Covariance from saved Poisson quadrature fits

## 1. Goal

Use ordinary `vcov(fit)` to read the fixed-effect covariance and
correlation matrix from saved Poisson quadrature inputs.

## 2. Implemented

The default report selects the fixed intercept block of the full
inverse information. Use `parm = nothing` for the full working-scale
matrix or `format = :matrix` to supply response names in fitted order.

## 3a. Decisions and Rejected Alternatives

Report the marginal fixed-effect covariance. Inverting just the
fixed part of the information would condition on the fitted loadings
and give a different covariance.

## 4. Files Touched

The covariance method and shared normalization are in `src/r_api.jl`.
The guide, README and paired oracle illustrate the saved-data calls.

## 5. Checks Run

Both R builds returned byte-identical tables. All 38 focused and 55
neighboring Julia checks passed. The largest gap against the pinned R
report was 1.97e-7 for covariance and 8.84e-7 for correlation.
The guide rendered with both languages.

## 6. Tests of the Tests

The original one-argument Julia covariance call had no method for
this fit. One example permutes the wide response formula, and the
masked example uses the sorted long response labels. The oracle
compares covariance and correlation by those fitted keys.

## 7a. Issue Ledger

The ordinary covariance row now includes complete and masked
loadings-only Poisson quadrature. The nested profile work remains
with the existing owner.

## 8. Consistency Audit

The fixed block agrees with the original explicit-data Julia
method, and its diagonal is the squared standard error from the
same fitted quadrature information. The Laplace explicit-data call
has its own regression check.

## 9. What Did Not Go Smoothly

The two layouts put the response labels in different orders. Row
positions alone would compare the wrong intercepts.

## 10. Known Residuals

The package suites and both sites still await the final integrated
revision after the nine assigned keys close.

## 11. Team Learning

Check a fixed-effect covariance block separately from its standard
errors, correlation matrix and the conditional information block.

## 12. Cross-Product Coverage

This covers regular rank-one Poisson quadrature with complete and
masked counts. It does NOT cover nested quadrature or calibration.
