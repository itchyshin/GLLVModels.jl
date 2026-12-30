# Saved Poisson quadrature training predictions

## 1. Goal

Use ordinary fitted and prediction calls to read a Poisson quadrature
fit's conditional training values on the response and link scales.

## 2. Implemented

`predict(fit)` and `fitted(fit)` read the saved response matrix and
mask on the Poisson quadrature route. The named matrix and table use
the same fitted values as the plain matrix.

## 3a. Decisions and Rejected Alternatives

A measured response and a retained prediction position answer different
questions. Return predictions across the original grid, with zero fitted
latent mode for a completely unmeasured unit. The existing explicit
response and mask arguments remain available.

## 4. Files Touched

The ordinary methods are in `src/r_api.jl`. The existing paired wide
and long formula oracle now checks the saved reports and both scales.
The post-fit guide shows the Julia and R calls.

## 5. Checks Run

Both R builds returned byte-identical link and mean reports. All 80
focused Julia checks and 116 existing bridge checks passed. The largest
gap against pinned R was 4.43e-6 on the link scale and 8.64e-6
for the fitted means. The focused guide rendered with both
language examples.

## 6. Tests of the Tests

The previous methods required a response matrix and rejected an
ordinary call on both checked fits. The oracle independently checks
the R response-scale means against the exponentiated link, then
verifies the named Julia rows by unit and response. A wholly
unmeasured unit checks that retained rows keep their fixed predictor.

## 7a. Issue Ledger

The fitted and prediction rows now cover complete and masked
loadings-only Poisson quadrature fits from both formulas. The
existing nested profile draft remains separate.

## 8. Consistency Audit

The explicit and saved-data calls return the same training
predictors. The explicit-data Laplace call remains supported.
Both fitted scopes retain their established output type.

## 9. What Did Not Go Smoothly

The keyword form originally selected a Laplace-only bridge check
before it could read the quadrature fit's saved data.

## 10. Known Residuals

The integrated package and site checks still await the nine assigned
API keys. The comparison covers training predictions.

## 11. Team Learning

Compare response- and link-scale fitted reports on the same model
and verify their prediction grid separately from the likelihood count.

## 12. Cross-Product Coverage

This covers the checked rank-one Poisson quadrature fits and the existing
Laplace keyword call. It does NOT cover nested quadrature or fresh
prediction tables for quadrature.
