# Response-specific NB2 dispersion in latent predictor formulas

## 1. Goal

Fit a complete NB2 latent predictor through ordinary `gllvm` with
wide `responses(...)` and the long `response` and `unit` selectors.

## 2. Implemented

The new formula route fits a separate NB2 size for each response.
The default includes a response-specific unit variance. An explicit
`unique=false` keeps the shared loadings alone. The fit supplies
latent scores, named effects and Wald intervals, fitted counts,
prediction and unit covariance. Existing matrix fitters keep their
dispersion conventions.

## 3a. Decisions and Rejected Alternatives

The raw NB2 latent-predictor fitter uses one size for all responses.
The ordinary formula uses the grouped NB2 Laplace likelihood with a
size for each response. The latent predictor gives an offset along
the shared loading axes. The unique variance adds a separate
unit-level contribution. The NB2 size governs conditional count
variation and contributes trigamma to the optional log-scale
residual adjustment.

## 4. Files Touched

The quoted public entry, Poisson and NB2 formula adapters, fitted
checks in both engines, Julia reference help, README and parity
guide, its CSV asset, and the API ledger.

## 5. Checks Run

The 288 checks against R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`
and 288 checks against the corrected R naming candidate passed.
Julia starts from the data and matches the independently fitted
R likelihood within 8.1e-8 and the unit covariance within 3.0e-5
in the four-response pilot. All 134 focused and neighboring Julia checks passed, plus 282
Poisson paired regression checks.

The Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
The clean wide and long tutorial passed nine paired checks.
The Julia site rendered 39 pages and passed 25 navigation targets.
The corrected R candidate's existing 369-page site passed its audit.

## 6. Tests of the Tests

The fixture uses 450 units and four count responses generated with
different NB2 sizes. The test compares each fitted size and separately
checks the labels and approximate recovery of the response effects.
In the paired checks, the declared wide response order is changed and
the long rows are reversed. The same model is checked with the unique
argument omitted, true and false. The returned covariance is checked
with and without the optional log-scale residual. A separate mode
calculation uses the pinned fitted coordinates in both layouts.

## 7a. Issue Ledger

Eight scoped cases bring the ledger to 1,067 cases on 200 of 284
pinned keys. The inventory deletion controls passed.

## 8. Consistency Audit

The public examples use `nbinom2()`, `responses(...)` and the
long `response` and `unit` selectors. The formula reports use
the same prediction scale defaults as the pinned count model.
The fixed-only prediction uses response intercepts and a known unit
uses its fitted effects. The variance shares exclude the NB2 residual
adjustment.

## 9. What Did Not Go Smoothly

Two smaller fixtures pushed a fitted NB2 size to the Poisson
boundary despite a successful R optimizer exit. The shared-only
and boundary likelihoods agreed at the same fitted parameters.
A larger fixture with higher counts gave finite sizes and
positive unit variances on the default route. A native test import
also reached outside the test environment. The test now uses the
package's available trigamma function.

The ordinary Julia boundary refit independently reached the same log
likelihood within 1.12e-7. Three sizes exceeded the package's NB2
boundary threshold in both engines. The raw estimates at that limit
varied greatly while fitted likelihood agreed.

## 10. Known Residuals

The paired formula evidence is for complete, unweighted log-link
NB2 with one latent axis and one numeric unit predictor. The generic Julia
diagnostic table currently refuses the formula fit at its loading
accessor. A public boundary report remains open. Higher ranks, weights, missing responses, and other conditional
dispersion structures have no claim from this slice. The full Julia
suite is pending.

## 11. Team Learning

A successful raw optimizer code can accompany a fitted size at
the Poisson limit. Compare point likelihood at common coordinates,
fit recovery at an interior case, and the boundary verdict separately.

Memory receipt: D-392.
Golden Set: reversed source rows, reordered wide responses,
distinct NB2 sizes, omitted and explicit unique variances, and
both prediction scales.

## 12. Cross-Product Coverage

Complete rank-one NB2 data with two unit variance structures,
one numeric latent predictor, both layouts, retained and fresh
predictions, Wald effects and covariance.
<!-- check-after-task.R scope marker: does NOT cover -->
