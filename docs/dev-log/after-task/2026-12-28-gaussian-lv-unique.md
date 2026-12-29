# Response-specific variance in Gaussian latent predictor formulas

## 1. Goal

Fit and report the default response-specific unit variances from
the ordinary Gaussian latent predictor formula in both layouts.

## 2. Implemented

The default `latent(..., lv=~x)` fits the shared loadings and a
diagonal of response-specific unit variances. Observation SD is
fixed at the pinned R convention or a supplied positive
`known_sigma_eps`. Users can still choose `unique=false`.
The ordinary workflow reports effect estimates and Wald bounds,
named score components, covariance, variance shares and conditional
or fixed-only predictions.

## 3a. Decisions and Rejected Alternatives

The Gaussian marginal integrates the unit score and the separate
response-specific effects. Center the design and measurements
when fitting to profile out the response intercepts. Add known
observation noise to the likelihood covariance and keep it
separate from the reported unit covariance. Conditional prediction
uses the entire fitted unit block.

## 4. Files Touched

The Gaussian formula and fixed-observation-SD likelihood,
covariance and prediction methods, paired and native tests,
the Julia help and guide, and the parity ledger.

## 5. Checks Run

The 1,198 paired checks use the corrected R naming candidate and R
pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`. The 292 earlier
shared-residual comparisons and 105 native and neighboring
checks also passed. Both tutorial sections ran from clean
sessions and passed 18 Julia assertions.

The Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Julia rendered 39 pages and passed 25 navigation targets.
The corrected R naming site's 369-page audit passed.

## 6. Tests of the Tests

Leave `unique` omitted, then set it explicitly. Reverse the
declared wide response order and the long input rows. Compare a
supplied observation SD on both a unique and a shared-only fit.
The prediction test contrasts the actual fitted conditional
mean with the score-only contribution. Supply a changed predictor
for both a known and an unseen unit in fresh rows. The reported
keys identify which conditional effects come from training.
A six-response fixture exercises both latent axes. Two supplied
observation SDs drive the fitted unique variances close to zero,
while point fits, effect reports and predictions remain comparable.

## 7a. Issue Ledger

Seven scoped cases bring the ledger to 1,051 cases on 200 of
284 pinned keys. Both inventory deletion controls passed.

## 8. Consistency Audit

Both reader examples use the same supplied table. The named
unit covariance, total measured covariance and variance shares
keep the observation variance distinct. The explicit
`unique=false` shared-residual tutorial remains runnable.

## 9. What Did Not Go Smoothly

The first paired run passed the score and covariance comparisons
but missed the separate response-specific contribution in the
conditional predictor. Using the whole fitted unit covariance
in the conditional mean corrected that difference. The fresh-row
checks then verified the same contribution for known units.

## 10. Known Residuals

The paired cases cover one and two axes with one measurement per
response and unit. Pinned R's boundary diagnostic is separate
from the successful raw optimizer flag. The checks compare point
likelihoods and reported Wald numbers at the tested boundaries.
The public convergence verdict, weights, refits and non-Gaussian
models need separate evidence. The full Julia package suite is pending.

## 11. Team Learning

Matching the latent scores does not establish conditional
prediction agreement when a fit also has response-specific
effects. Compare the conditional predictor and the score-only
contribution at the same fitted values.

Memory receipt: D-392.
Golden Set: both layouts, omitted and explicit unique variances,
supplied positive observation SD, the fixed-SD shared-only fit,
and reordered responses and fresh unit keys.

## 12. Cross-Product Coverage

Complete rank-one and rank-two Gaussian fits, numeric latent predictor,
both layouts, fixed observation error, response-specific variance,
conditional and fixed predictions and Wald effect summaries.
<!-- check-after-task.R scope marker: does NOT cover -->
