# Fixed-effect confidence intervals for Gaussian spatial fits

## 1. Goal

Expose ordinary Julia fixed-effect intervals for the checked complete Gaussian
mesh models. Verify the default profile and explicit Wald choices separately
against the frozen gllvmTMB runtime and the response naming candidate.

## 2. Implemented

Use `confint(fit; parm = "b_fix[1]")` for the profile and
`confint(fit; parm = "b_fix[1]", method = :wald)` for fixed-effect Wald
bounds. The named matrix preserves numeric selector order and repetition.
R's indexed fixed-effect labels select unique rows in fitted order. The
long and wide formula cases use the corresponding fitted term names.

## 3a. Decisions and Rejected Alternatives

The profile uses the adaptive displacement grid and signed-root crossing
interpolation used by pinned R. Exact root solving on the same checked
likelihood can give different endpoints. The existing Julia native matrix
methods keep their defaults.

For a Gaussian latent field with common observation variance, the singular
vectors of the loading matrix rotate the residuals into independent axes.
Each spatial axis then uses the existing scalar sparse Gaussian likelihood.
The remaining axes use the Gaussian observation likelihood alone.

## 4. Files Touched

The quoted spatial fit stores the fixed-effect name prefix. Its inference
file implements fixed-effect intervals using the retained fit. The paired
oracle scripts test the public calls and grid. The Julia guide and the R
naming candidate article show the profile and Wald calls.

## 5. Checks Run

All 499 paired and identity-scale checks and 62 native SPDE checks passed.
The first profile on each of six mode and layout combinations agrees with
pinned R within 7.5e-7. The guides agreed within 5.8e-8 over 20 point
predictions, standard errors, covariance values and interval endpoints.

The Julia site passed 39 rendered pages and 25 navigation targets.
Its API reference shows the spatial interval method. The R build updated the
changed vignette and verified 369 rendered pages. Both clean tutorials
display the interval calls and the spatial fixtures match the downloads.

R pin 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia base f2655ddc089f1619e3d5a03acbbef1c1f2571f16.

## 6. Tests of the Tests

The scripts check numeric selectors that repeat a position and indexed
selectors that repeat a label. A search restricted to a small interval
cannot cross the cutoff and returns NaN bounds with a warning. A capped
fit with finite point predictions also returns unavailable intervals.
The paired check compares sampled coordinates and profile likelihood values
independently of the public endpoint comparison.

## 7a. Issue Ledger

One new scoped confint case brings the count to 1,116 cases on 220 of
284 pinned keys. The inventory deletion controls passed.

## 8. Consistency Audit

The exact Gaussian objective agrees with the original sparse likelihood at the
fit and at shifted coefficient and range coordinates. The adaptive profile
points agree within 2e-6 in coordinate and 3e-5 in negative log likelihood.
Wald uses the independent check of the fixed-effect observed covariance.
Profile checks use the fitted likelihood and nuisance refits.

## 9. What Did Not Go Smoothly

The first probe repeatedly fit a latent mode in its Gaussian likelihood.
It reached its two-minute limit after the two independent-field layouts
and was stopped. The direct Gaussian marginal passed the subsequent probe
for all six fits. A scratch regression used the old private fit constructor
and needed the new name field. Its public-fit checks had passed.

## 10. Known Residuals

The tests cover a fixed-effect target on checked complete spatial fits with
fixed spatial strength. Range, attenuation and loading inferences remain
open. The full package test suites have yet to run for the broader lane.

## 11. Team Learning

Check constrained likelihood values, the sampled grid and the reported
endpoints separately. In the Gaussian case a response rotation can replace
repeated latent mode solves when observation variance is common.

Memory receipt: D-392.
Golden Set: three Gaussian mesh modes, wide and long input, three fixed
coefficient selectors, a capped fit and an interval search with no crossing.

## 12. Cross-Product Coverage

The checked scope covers fixed-effect profile and Wald intervals on complete
Gaussian independent, dependent and rank-one spatial models with fixed rho.
This case does NOT cover loading, range or variance-component intervals,
estimated attenuation, incomplete spatial data or non-Gaussian fits.
