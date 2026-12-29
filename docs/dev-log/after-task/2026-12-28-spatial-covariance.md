# Gaussian spatial field covariance reports

## 1. Goal

Expose the fitted spatial field covariance through ordinary Julia
extract_Sigma and extract_Omega, and verify how pinned R handles the
shared and unique parts, labels and absent tiers.

## 2. Implemented

The dependent and latent formulas report the named field coefficient
covariance. The shared component is the loading covariance. The unique
component is a named field variance vector. Total covariance adds the
unique diagonal and supplies a correlation matrix.

The fixed-strength scalar and independent formulas refuse the spatial
loading report. A missing unit or observation tier returns nothing.
Omega needs an explicit spatial tier and adds repeated tiers in order.
The residual split reports zero implicit and observation-level diagonal
terms for these fits. The single residual-scale accessor refuses.

## 3a. Decisions and Rejected Alternatives

Use the fitted loading scale before mesh projection. Spatial covariance
at observed locations multiplies the response coefficient covariance
by the projected mesh covariance. Independent Gaussian noise contributes
only to the observation diagonal. The named covariance report keeps
each quantity on its fitted scale.

## 4. Files Touched

The new spatial covariance adapter reuses the ordinary named covariance
and Omega representations. The R and Julia tests extend the existing
spatial oracle. The Julia paired guide and the R article explain the
spatial tier, the field variance diagonal and the selection rules.

The reference behavior is from the pinned R implementations in
R/extract-sigma.R, R/extract-omega.R and R/methods-gllvmTMB.R.
The Julia implementation uses the fitted model and existing report
helpers.

## 5. Checks Run

The combined pinned suite passed 370 assertions, including 198 new covariance checks and the previous spatial simulation, residual and plotting checks. The native post-fit file passed 75 assertions. Both R libraries reproduced 26 covariance fixture tables each. Both clean guides ran and their numerical matrix and vector comparisons passed. The local Julia site passed 39 pages and 25 navigation targets. The 369-page R site includes the updated article.

Pinned gllvmTMB 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia base f2655ddc089f1619e3d5a03acbbef1c1f2571f16.

## 6. Tests of the Tests

Check the axis names before comparing either matrix. An independent
Cholesky calculation projects the mesh covariance to selected fitted rows
and adds observation variance only on the diagonal. The independent and
scalar fits are negative controls. The two repeated Omega selections
check that the API adds both occurrences, while absent tiers contribute
nothing.

## 7a. Issue Ledger

Five scoped cases were added. The ledger has 1,134 verified cases on
221 of 284 pinned entries. The name inventory and deletion controls passed.

## 8. Consistency Audit

The combined covariance and neighboring tests passed at shared fitted
coordinates. The independently fitted tutorial reports agree to 1.2e-6
relative to the largest entry in the total and shared matrices. The
unique variance vector agrees to 2.3e-6 on the same scale calculation.
The original training panel has two unique variances near zero, so the
per-entry relative error is not meaningful for those components.

The pinned and naming-candidate R covariance blocks agree within 8e-8
relative to the largest entry. Their response labels and field layouts agree.

The next R probe extracted the spatial covariance table, ordered pairs and
point correlations. With an explicit sample size, the Fisher-z report
matches the analytic transform. The spatial Wald spelling uses the same
heuristic with the fitted unit count. The spatial bootstrap request falls
back to the same numerical limits and retains a separate interval status.
Those correlation interval reports are separate
from covariance extraction.

## 9. What Did Not Go Smoothly

The first default probe expected all missing tier requests to raise.
Pinned R returns NULL for the absent default Sigma tier and raises for
omitted Omega tiers. The paired tests distinguish those return paths.

## 10. Known Residuals

The spatial covariance and correlation tables still need ordinary fitted
Julia methods. The full package suites remain part of the parity goal.

## 11. Team Learning

Verify the loading scale, projected covariance and observation noise
independently. A correctly labelled covariance can still describe a
different random quantity than the one the reader wants.

Memory receipt: D-392.
Golden Set: named dependent and latent covariance matrices, with and
without a unique field, explicit Omega tiers, and fixed-strength
scalar and independent refusals.

## 12. Cross-Product Coverage

This result does NOT cover missing spatial panels, non-Gaussian spatial
likelihoods, varying source strength, combined structured sources or
interval calibration.
