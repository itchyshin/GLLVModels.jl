# Replicated Gaussian simulation and residuals

## 1. Goal

Verify the ordinary Julia simulation, residual and prediction
calls for replicated Gaussian fits in both data layouts. Compare
draw order and fitted means independently.

## 2. Implemented

The Julia simulator redraws both Gaussian tiers by default.
Conditional draws retain the fitted effects. Fresh predictions
handle fitted, missing and unseen observation records separately.
Residual tables retain the unit and record keys, and exact CDF
and simulation-rank reports reuse the shared Gaussian routines.

The local R naming candidate now resolves `response` in fresh
simulation through the same alias check as prediction.

## 3a. Decisions and Rejected Alternatives

An explicit seed uses the pinned R stream. Optional level orders
and loading signs select the reference factor coordinates.
For fixed-only Julia prediction, `rule = :gllvmtmb` checks
supplied record labels. The established fixed-only call continues
to use the response intercepts.

## 4. Files Touched

The replicated fit and its diagnostics, paired oracle and native
tests, reader guide and diagnostics reference, R naming helper
and test file, and the local acceptance records.

## 5. Checks Run

The paired checks cover both layouts, reversed declared group
order, shuffled training rows, and fitted points at an interior
solution and a binding observation variance. The 188 native
and neighboring checks passed. The clean guide ran 12 previous
checks and eight new checks.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

All 328 paired checks passed against pinned R and the corrected
local R candidate. The candidate naming suite passed for pure
Poisson and mixed Gaussian–Poisson simulation. The Julia site
rendered 39 pages and passed 25 navigation targets.
The fresh 369-page R candidate site passed its source and HTML audit.

## 6. Tests of the Tests

At a shared interior covariance point the largest centered
marginal draw difference was 1.34e-14. Independently fitted
marginal draws differed by up to 5.96e-5. Centering fresh draws
isolated their observation noise, which agreed within 6.00e-15.
A combined-diagonal Julia fit ties every conditional draw with
the measurement and uses the seed-plus-one uniforms exactly.

## 7a. Issue Ledger

Five cases bring the ledger to 1022 cases covering 195 of 284
pinned API entries. Both inventory deletion controls and the
297-file installed R pin check passed.

## 8. Consistency Audit

The Julia guide shows the same post-fit calls for its wide and
long examples. The diagnostic reference links to that section.
Conditioning, input-row keys, and output layout are checked
separately from the fitted covariance.

## 9. What Did Not Go Smoothly

The first paired run exposed small differences between the
engines' fitted fixed means. The final tests compare means and
random increments separately. Exact ties also needed a stable
conditional mean calculation. The R alias probe caught negative
fractional fresh draws from a Poisson fit because the canonical
response label entered the Gaussian fallback. The candidate fix
preserves family dispatch and the legacy spelling.

## 10. Known Residuals

The Julia exact CDF requires a positive known observation SD
on this route. At the binding variance floor, expressing tiny
latent unique variances as a difference from total variance
caused up to 1.25e-9 difference in centered draws. The full
parity inventory and package-wide checks remain open.

## 11. Team Learning

Marginal likelihood and covariance agreement leave the assignment
of random draws to latent axes undetermined. Test the loading
orientation, group level order and observation row order before
comparing individual draws. Also test a new response-label alias
through family-aware simulation, even when predictions already
match.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: interior and binding fits, reversed group levels,
fresh numeric keys read as labels, and zero-SD conditional ties.

## 12. Cross-Product Coverage

Complete Gaussian replicated simulations and residuals, both
layouts, fresh unit and record keys, and canonical versus legacy R
simulation labels. Predictive plots, latent-score uncertainty and
models outside these Gaussian and naming fixtures remain open.
The naming regression uses uniquely named fresh columns. An
independent static review confirmed the checked Julia routes
and the shared R alias resolution.
<!-- check-after-task.R scope marker: does NOT cover -->
