# Standard errors for missing Gaussian responses with latent scores

## 1. Goal

Match pinned R's three fitted uncertainty routes for missing Gaussian
responses with one or two ordinary latent factors. Make the reports available
through the existing Julia `predict_missing(fit)` entry point.

## 2. Implemented

The default `quad` route adds the diagonal score variances to the fixed
effect contribution. The score variances include both conditional uncertainty
and the sensitivity of the conditional score to the fitted parameters.
The `joint` route includes fixed-effect and score covariances.
`joint_load` also includes the direct loading derivatives. All three
routes keep the point prediction and add the fitted observation variance when
reporting the standard error of a new observation.

## 3a. Decisions and Rejected Alternatives

The code applies the joint covariance through its unit blocks. It uses the
marginal fitted covariance, the conditional covariance for each requested
unit, and the derivative of the mode at the fitted point. It never needs a
dense covariance over all fitted and latent coordinates.
A rank-two test distinguishes the diagonal approximation in `quad` from
the covariance terms in the joint reports.

## 4. Files Touched

The fitted report uses `src/r_api.jl`. The pinned R and Julia checks are
in `tools/r_oracle/gaussian_latent_predict_missing`. The existing native
missing-response test now checks the three report routes. The paired
guide, post-fit reference and README show the supported options.

## 5. Checks Run

All 168 paired checks passed across both ranks and layouts. The pinned
and naming-candidate R reports matched byte for byte. All 114 rank-zero
and native checks passed. Both languages ran the exact new examples
against the site's Gaussian dataset. The Julia example ran without
R or Rscript on PATH.

The Julia site rendered 39 pages and verified 25 navigation targets.
The paired guide and post-fit reference show the uncertainty routes.
The local R naming candidate passed its 369-page source audit.

R oracle `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The fixture contains partially measured units and a unit with all four
responses missing. The latter retains prior score covariance, with zero
mode sensitivity. The three standard errors agree there and differ on
partially measured units. Shuffled long input exercises the stored source
row map. Both layouts fit 376 measured cells and identify eight missing
cells at both ranks.

## 7a. Issue Ledger

Three scoped cases extend the existing `predict_missing` row. The
ledger has 935 cases across 178 of 284 pinned keys. Both deletion
controls passed.

## 8. Consistency Audit

The default point call, explicit matrix path, and rank-zero quad report
passed their regressions. The file preflight found other documentation
branches. Their changed sections were separate from the missing response
section. The full core and package suites remain open.

## 9. What Did Not Go Smoothly

A pilot based on conditional variances alone underestimated the reported
score variances in partially measured units. The exact R joint precision
identified the omitted fitted-coordinate contribution and gave an
independent check before the change.

## 10. Known Residuals

Simulation and bootstrap reports remain open, along with non-Gaussian
missing response prediction. The checked uncertainty scope is ordinary
Gaussian ML with loadings only.

## 11. Team Learning

In a unit without measurements, a prior variance can still contribute
to the width of a prediction interval. Use one completely unmeasured
unit alongside partial masks when checking fitted uncertainty.

Memory receipt: D-392 and the ordinary Julia workflow decision.
Golden Set: rank one and rank two, two layouts, three uncertainty routes,
and both partially measured and completely unmeasured units.

## 12. Cross-Product Coverage

The evidence covers three Gaussian ML uncertainty routes and both
point prediction scales on tested ordinary latent-factor fits.

`does NOT cover`

Simulation or bootstrap reports, structured random effects, or
calibrated interval coverage.
