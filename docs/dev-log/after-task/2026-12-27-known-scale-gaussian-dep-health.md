# Fixed-mean uncertainty for known-SD Gaussian units

## 1. Goal

Check the covariance, standard errors and fit-health report for
complete Gaussian dependent unit fits in both layouts.

## 2. Implemented

Ordinary `vcov` returns the named response-intercept covariance
or its correlation matrix. `standard_errors` returns the matching
fixed-mean table. The fit-health report checks the fitted score,
boundary, loading structure and fixed-mean SEs. It reports full
analytic working-coordinate curvature for the interior fit.

## 3a. Decisions and Rejected Alternatives

The fixed-mean block is the fitted marginal covariance divided by
the number of units. It stays available at the covariance floor.
Full curvature at that floor is unavailable in the Julia report.
Julia leaves optimizer and TMB-specific report fields missing.
The caller-fixed observation SD clears the estimated-scale check.

## 4. Files Touched

The Gaussian dependent fit file defines the new post-fit dispatches.
The paired `known_scale_gaussian_dep_health` scripts check the
pinned and naming-candidate R reports. A native test joins the
automatically discovered tests. The parity guide shows both layouts.

## 5. Checks Run

The paired suite passed 426 assertions. The native regression
passed 11 checks, including scales of 1e-80 and 1e80 and a
finite-difference score test away from the optimum. Both naming
routes agree on coefficient keys. The maximum paired fixed-mean
covariance difference is 1.18e-9. All 600 neighboring prediction and plot regression checks passed.

The clean guide matches 32 matrix values and 20 comparable health
verdicts. The largest matrix gap is 9.45e-7 on correlations.
The build verified the guide, the data download, 39 Julia pages and
25 navigation targets. The existing 369-page R candidate audit passed.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

Check interior, binding floor and skipped standard errors
independently for wide and reversed long data. The explicit strict
thresholds exercise four fitted-data checks but leave the fixed SD
check passing. The covariance test normalizes after changes to
response scale. The score test holds fitted coordinates fixed,
moves a measured value and evaluates a separate dense likelihood.

## 7a. Issue Ledger

Three scoped entries record the covariance, fixed-mean SEs and
fit-health report. The ledger has 982 cases on 185 of 284 pinned
keys. Deleting either an export or a registered method is detected.

## 8. Consistency Audit

The diagnostic table exposed through residual and predictive
reports returns the same fit-health rows. The report separates the
fixed intercept block from the full loading coordinates. The
independent numerical review cleared the scoped changes after
correlation normalization and the known-SD threshold correction.

## 9. What Did Not Go Smoothly

A correlation formula multiplied two finite variances before taking
their square root. That product overflowed or underflowed at extreme
response scales. Normalizing the fitted factor before multiplication
preserves the valid correlations. R's mapped-off SD rule also differed
from a threshold applied to an estimated scale.

## 10. Known Residuals

R numerically ranks its reported full covariance. The Julia analytic
rank is scoped to the interior solution. Optimizer codes, restart
records, uncertain boundary loading curvature and other model routes
remain open in the inventory. The next R probe verified fixed-mean
profiles at the interior, floor and skipped-SE fits. The project-wide
suite and release checks remain open.

## 11. Team Learning

Check whether a threshold concerns an estimated or a supplied
parameter. Compare fixed-mean covariance, full information and
the optimizer report separately. The same recommendation was
shared with the DRM lane.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: two layouts, interior, covariance floor, skipped SEs,
finite-difference score and rescaled covariance controls.

## 12. Cross-Product Coverage

The paired fits use complete unweighted Gaussian data, one response
vector per unit and a known positive observation SD.

Does NOT cover incomplete training data, estimated observation SD,
profile intervals, weights or additional fitted covariance tiers.
