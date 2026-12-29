# Gaussian spatial covariance tables and correlation intervals

## 1. Goal

Make the fitted spatial field available through ordinary Julia
covariance, truth-comparison and correlation tables. Verify the
columns, selectors and interval conventions against pinned gllvmTMB.

## 2. Implemented

The point table reports shared, unique and total spatial field
covariance on the fitted loading scale. It retains existing matrix
entry selectors. The truth comparison aligns matrix axes by response
label. The correlation table supports pair selection, lower-triangle
and full-matrix reports, and explicit Fisher-z limits.

On the tested fits, pinned R reports Wald limits when bootstrap is
requested. Julia uses the same Fisher-z calculation and reports the
actual method as Wald. The interval status preserves the distinction
between a requested bootstrap and an explicit Wald interval.

## 3a. Decisions and Rejected Alternatives

The default effective sample size is the fitted unit count. It counts
replicated coordinates separately and excludes mesh nodes that have
no fitted unit. A rank-one field without a unique component has exact
unit-magnitude correlations, so it does not get a finite interval from
floating-point rounding. The fitted unit tier is still the default for
ordinary covariance extraction.

## 4. Files Touched

The Julia spatial table adapter reuses the point-table and correlation
helpers. The pinned contract was checked against gllvmTMB's
covariance-table and correlation accessors. The paired spatial oracles,
native spatial post-fit tests, Julia reference and structured-dependence
guide, README, and R structured-source article record the new behavior.

## 5. Checks Run

The combined pinned Julia test passed 1,295 assertions and the native
spatial post-fit test passed 83. The pinned and naming-candidate R
libraries ran the spatial oracle. The clean Julia and R guides ran
with the six covariance rows matching to 1.13e-6 relative to the largest
reference magnitude. The selected correlation and its limits differed
by at most 1.26e-6. The neighboring point covariance suite passed
1,005 assertions. The local 369-page R site rendered the updated
article, including the checked calls. The local Julia site passed its
39-page reader audit and all 25 navigation targets.

Pinned gllvmTMB 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia base f2655ddc089f1619e3d5a03acbbef1c1f2571f16.

## 6. Tests of the Tests

Reverse both axes of the truth matrix before comparing it with a fit.
Check the effective sample size independently of the mesh and the
number of distinct coordinates. Compare interval status separately
from endpoints. Fit an exact rank-one model and include a small
panel to check the two distinct reasons for unavailable limits.

## 7a. Issue Ledger

Six scoped cases were added. The ledger has 1,140 verified cases across
221 of 284 pinned API entries. Inventory and deletion checks passed.

## 8. Consistency Audit

Fit both layouts in clean processes using the published code blocks.
Compare report labels before numbers, then compare point estimates
and interval limits separately. The Julia guide also checks the
original rank Q–Q asset byte for byte.

## 9. What Did Not Go Smoothly

Pinned R calls the spatial bootstrap fallback Wald but gives it a
different status from an explicit Wald request. The test checks both
fields and verifies that the bounds agree. The older grouped
correlation regression passed 428 checks and failed 33. It already
disagrees with pinned R at the fit likelihood. Removing the new
spatial adapter reproduced all 33 failure expressions and values.

## 10. Known Residuals

The full package suites remain part of the parity goal. The spatial
report still needs evidence outside the checked complete Gaussian fits.

## 11. Team Learning

Record the requested interval, the implemented interval and its
validation status as separate facts. An identical pair of endpoints
can carry a different status and imply a different workflow.

Memory receipt: D-392.
Golden Set: three supported formulas, scalar and independent refusals,
reverse named truth, rank-one intervals, and bootstrap fallback.

## 12. Cross-Product Coverage

This result does NOT cover missing spatial panels, non-Gaussian spatial
fits, varying source strength, combined sources or interval calibration.
