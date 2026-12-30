# Draw the diagonal Gaussian random-slope report from an ordinary fit

## 1. Goal

Finish the diagonal Gaussian slope interval and display keys by reusing
the existing #2065 implementation and the #2310 numerical fixes.

## 2. Implemented

Quoted wide and long formulas accept an independent unit intercept and
one numeric slope per response. The formula report returns one interval
row per response on the SD or variance scale. Its text display describes
the intervals as uncalibrated.

## 3a. Decisions and Rejected Alternatives

The matrix fitter and its existing report retain their original
interface. The formula route uses that same likelihood and selects only
the slope rows for the paired report. Julia uses `indep`; the pinned R
augmented model still takes `unique`.

## 4. Files Touched

`src/per_trait_random_slope.jl` carries the #2310 matrix fitter.
`src/r_api_per_trait_slope.jl` builds the formula design and report.
The paired fixture and tests are under `test/`. The illustrated
formulas are in the derived-interval guide.

## 5. Checks Run

All 822 Julia assertions passed. The paired formula and report suite
passed its 229 checks on the 900 measured cells. The preserved #2310
matrix suites passed 593 checks. The pinned and naming R libraries
produced identical wide and long SD and variance tables and print
headings.

## 6. Tests of the Tests

The long table is reversed before fitting. The input check rejects a
changed predictor in one response because the checked model needs a
shared observation design. The numeric report comparison uses both
scales so the variance view cannot accidentally relabel the SD values.

## 7a. Issue Ledger

The two keys `slope_sd_ci` and `print.gllvmTMB_slope_ci` have a paired
receipt for the ordinary diagonal Gaussian route.

## 8. Consistency Audit

The preserved matrix suite verifies the stabilized likelihood,
gradient, and named report. The formula check separately matches the
measured cell count, fitted likelihood, Wald rows, and print headings.

## 9. What Did Not Go Smoothly

The first Julia long fit failed because a missing optional observation
selector entered the sort key as `nothing`. The row key now uses an
empty tuple for the omitted selector.

## 10. Known Residuals

Final package and site checks run after the remaining parity work is
integrated.

## 11. Team Learning

Check the ordinary formula, post-fit rows, and printer separately.
A valid matrix likelihood or a correct interval table does not show
that the reader can fit and inspect the same model through the guide.

## 12. Cross-Product Coverage

The paired receipt covers the diagonal Gaussian model with one numeric
slope. It does NOT cover shared loading slopes or calibrated coverage.
