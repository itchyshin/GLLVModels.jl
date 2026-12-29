# Gaussian rank selection from long and wide tables

## 1. Goal

Let readers compare ordinary Gaussian latent ranks directly from
either table shape. Run the same candidate models, keep existing
wide defaults, and compare the reports against pinned gllvmTMB.

## 2. Implemented

Use `select_lv(@formula(value ~ 1), long; response, unit, d_max)`
with separate response intercepts, shared Gaussian residual SD
and a loadings-only latent covariance. Each response and unit pair
requires one finite measurement. The selected fit in `.best` keeps
the fitted matrix, design and sorted labels.

## 3a. Decisions and Rejected Alternatives

Both ordinary formula methods call the same candidate fitter.
The default formula criterion counts units in both layouts.
Choose cell BIC or AICc explicitly. The long entry point uses the
existing complete Gaussian grid handler and accepts only an
intercept formula. It keeps rank selection separate from
constructing a new Gaussian likelihood.

## 4. Files Touched

`src/r_api.jl` adds the long method and shares the candidate
report code. The README, API help, rank-selection guide, and
paired parity example document the formula. The pinned tests
live in `tools/r_oracle/gaussian_long_rank.{R,jl}`, with a native
regression in `test/auto/test_gaussian_long_rank.jl`.

## 5. Checks Run

Both R runtimes reported identical candidate tables. All 144
paired Julia checks passed across the guide and the separating
fixture. Julia's two layouts matched exactly on fitted
likelihood and scores, selected covariance and predictions.
The pinned comparison checked each numerical score within 2e-6.
The copied R and Julia examples each printed identical tables
in both layouts. The Julia guide also verified unit BIC as
the default for both formulas. The standalone example rendered
and the Julia reader-source check passed. The new native regression
passed eight checks, and the existing model-selection suite passed
121.

## 6. Tests of the Tests

The separating fixture selects one axis by cell BIC and two by
unit BIC. Both fixtures reverse their physical long-row order.
The paired checks also refuse missing and duplicate grid rows,
missing observations, unsupported formulas and families, and
invalid rank limits.

## 7a. Issue Ledger

The inventory adds one scoped case. It now has 1,325 cases on
275 of 284 pinned keys. Both inventory deletion controls pass.

## 8. Consistency Audit

Rose confirmed the shared fitter, unchanged wide defaults, same
criterion, input checks and retention of the selected fit.
Sorting applies to the fitting grid, so post-fit output follows
the fitted labels rather than the physical long-row order.

## 9. What Did Not Go Smoothly

Pinned R includes the unit-BIC column only when that criterion
is requested. The oracle now checks that result against the
likelihood and fitted parameter count, then uses the same
formula for the other criteria.

## 10. Known Residuals

This slice does NOT cover rank selection with missing values,
fixed slopes, additional covariance sources or other response
families.

## 11. Team Learning

A fixture where cell and unit BIC choose different ranks detects
an accidental change of penalty even when both fit likelihoods
match.

## 12. Cross-Product Coverage

The archived and naming R routines verify the two ordinary
Gaussian candidates with shared residual variance. This work
does NOT cover new rank-selection behavior in R or DRM.
