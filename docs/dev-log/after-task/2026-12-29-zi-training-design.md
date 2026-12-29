# Fitted designs and residual counts for zero-inflated models

## 1. Goal

Read the count-intercept design, number of observations and
residual degrees of freedom from ordinary zero-inflated fits.

## 2. Implemented

For the complete wide and long formula routes, Julia's ordinary
`modelmatrix`, `nobs` and `dof_residual` use the retained fit.
A matrix-entry fit can supply its response matrix for the counts.
The paired guide shows the three fitted count families.

## 3a. Decisions and Rejected Alternatives

Keep the observation count consistent with the existing Julia
matrix call. A supplied zero-trial cell is a count row with no
binomial information. Pinned R refuses that input. The numerical
design describes the count intercepts. The residual count
subtracts all free parameters, including the zero-inflation
intercepts and dispersion where fitted.

## 4. Files Touched

The methods are in `src/r_api.jl` and the paired tests in
`tools/r_oracle/zi_training_design.jl`. The guide is in
`docs/src/gllvmtmb-parity.md`. The executed snippets, reference
tables and preview are in `../gllvm-runtime/zi-training-design-1230/`.

## 5. Checks Run

Both R builds reproduced seven output tables byte for byte.
The Poisson, NB2 and grouped binomial fixtures have 360, 600
and 360 cells and residual degrees of freedom of 351, 588
and 351 respectively, in each layout. The two standalone
headings and the shared fitting-example link passed. All 40
focused Julia assertions passed.

## 6. Tests of the Tests

Compare the 2,640 design rows by unit and response keys across
the six fitted examples. Changing a returned design checks that
it cannot modify the fitted object. Test zero trials separately
from the positive-trial reference fits.

## 7a. Issue Ledger

This adds coverage to TD3 and the reader examples. The nine
assigned API keys remain open. The grouped-binomial native mask
fix in #2194 remains with its owner at acbc8b29b.

## 8. Consistency Audit

The guide explains how model dimensions and all free parameters
enter the residual count. The matrix fits can still use the
supplied input for the same observation and residual counts.

## 9. What Did Not Go Smoothly

The zero-trial R probe stopped during fitting. The native Julia
fit accepts a zero-trial cell, so it has a separate check and
is outside the paired R design comparison.

## 10. Known Residuals

The integrated package and site checks remain pending. With
missing responses, the existing zero-inflated Julia fitter has
a separate admission restriction.

## 11. Team Learning

Compare the design columns and the likelihood parameter count
independently. The model's free parameter count can exceed the
fixed-effect design width even with a single response intercept.

## 12. Cross-Product Coverage

This checks the complete ordinary zero-inflated count fits.
It does NOT cover model frames, reduced-rank selection or
formulas with additional fixed predictors.
