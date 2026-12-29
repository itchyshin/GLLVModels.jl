# Latent scores and loadings for replicated Gaussian fits

## 1. Goal

Expose latent scores, loadings and available Wald standard errors
through the ordinary Julia API for wide and long replicated data.

## 2. Implemented

Both tiers return named score and loading matrices.
`extract_ordination`, `extract_latent_scores`, `getLV`,
`extract_loadings` and `getLoadings` share the fitted axis
coordinates. Varimax and promax preserve the fitted contribution.
The score standard errors add conditional variance and uncertainty
in the fitted marginal parameters.

## 3a. Decisions and Rejected Alternatives

Use positive loading anchors by default. Explicit factor order and
loading signs align an R reference fit. Inference remains unrotated
and reports unavailable curvature or a binding unique-variance
boundary. Existing matrix-fit defaults stay in their own methods.

## 4. Files Touched

The replicated fit and score methods, paired R oracle, native
regression, both-layout worked example and parity evidence.

## 5. Checks Run

All 308 paired checks passed against pinned R and the corrected
R naming candidate. Independently fitted two-axis models agreed
within 1.21e-7 in likelihood, 2.50e-5 in covariance, and
3.53e-5 in fitted score-by-loading contribution.

The 198 Julia native and neighboring checks and 36 clean
tutorial checks passed. R pin
`217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

Julia rendered 39 pages and passed 25 navigation targets. The corrected R candidate also passed its complete local site audit.

## 6. Tests of the Tests

Reverse the factor levels and verify the returned labels.
Flip a loading sign and verify that its score also flips.
Check both rotation matrices at shared R coordinates, then
verify that rotated scores and loadings preserve the fitted
contribution from an independently fitted Julia model.

## 7a. Issue Ledger

Six scoped cases bring the ledger to 1028 cases on 195 of 284
inventory entries. Both inventory deletion controls passed.

## 8. Consistency Audit

The paired web example starts from the same wide and long
fits used for simulation. Its score and loading rows keep the
fitted unit, record and response labels. Independent review
checked the conditional Gaussian algebra, fitted-parameter
variance term and rotation transforms.

## 9. What Did Not Go Smoothly

The first oracle pass used tuple labels where a vector was
required. It also recomputed the R fit's intercept when testing
scores at shared parameters. Reading the actual fitted intercept
separated that small optimizer difference from the score and
rotation comparison.

## 10. Known Residuals

The checked rank-one fits verify Wald score standard errors.
Rank-two paired rotations use shared coordinates and separate
independent-fit checks for the likelihood, covariance and fitted
score contribution. Full score covariance, plotted confidence
ellipses and effects beyond the checked complete Gaussian formula
remain open.

## 11. Team Learning

Score standard errors include fitted-parameter uncertainty.
The conditional standard deviation alone differs from pinned
R by about 0.25 on the checked interior fit. Compare numerical
scores at the same fixed means and covariance before attributing
a difference to the extraction or rotation.

Memory receipt: D-392 and D-394.
Golden Set: both layouts, reversed factor order, signed axes,
rank-one standard errors and rank-two point rotations.

## 12. Cross-Product Coverage

Complete replicated Gaussian data, both formula layouts, unit
and record scores, named order and signs, rank-one uncertainty
and rank-two scores and rotations. Other fit classes and complete
ordination covariance remain open.
<!-- check-after-task.R scope marker: does NOT cover -->
