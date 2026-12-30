# Shared Gaussian slope from wide and long data

## 1. Goal

Show how to fit the same rank-zero Gaussian model from a wide table
and a long measurement table, with one slope shared by all responses.

## 2. Implemented

The paired guide now shows both layouts in Julia and R. R uses
`shared(x)` in its wide formula. Julia's wide route takes the response
matrix and a separate unit-level predictor table. The replay runs the
actual guide code and renders both languages in one local page.

## 3a. Decisions and Rejected Alternatives

Use the established formula-with-matrix interface for the wide Julia
example. Keep response intercepts in input column order and use the
same missing measurement cells and common slope in all four fits.

## 4. Files Touched

The example is in `docs/src/gllvmtmb-parity.md`. The replay and fixture
generator are under `tools/r_oracle`. The local final-run checklist
includes the new exact guide replay.

## 5. Checks Run

Both R builds returned identical named-candidate and pinned results.
All four fits use 160 measured responses and have 155 residual
degrees of freedom. The largest log likelihood gap is 1.80e-9,
and the largest coefficient gap is 6.15e-6. The guide rendered
after both languages ran in clean sessions.

## 6. Tests of the Tests

The Julia replay checks missing positions and separate response
intercepts before comparing the slope. It independently reconstructs
fitted means from the three intercepts and common slope. The R
replay checks the measured count against the original long outcomes.

## 7a. Issue Ledger

This extends the ordinary Gaussian fitting evidence and the paired
reader examples. The nine assigned API keys stay open.

## 8. Consistency Audit

The wide Julia example documents its response-by-unit matrix and the
exact way to count measured cells. The long Julia example keeps its
retained data. Both R spelling variants use the same covariate values.

## 9. What Did Not Go Smoothly

The guide previously showed the shared-slope wide formula only in R.
The Julia matrix example now shows what to pass when the inputs arrive
as a wide data table.

## 10. Known Residuals

The final integrated package and site checks still await their frozen
revision.

## 11. Team Learning

For equivalent wide and long models, check the count, residual degrees
of freedom, response labels and coefficient values separately.

## 12. Cross-Product Coverage

This covers the checked rank-zero Gaussian model with a common slope
and masked responses. It does NOT cover different predictor values
within a measurement unit.
