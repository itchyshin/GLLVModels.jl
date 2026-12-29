# Bootstrap uncertainty for missing Gaussian responses

## 1. Goal

Expose the pinned R parametric bootstrap through ordinary Julia
`predict_missing` for Gaussian latent-factor ML fits. Match seeded
intervals and refit counts in both layouts.

## 2. Implemented

`se_route = :boot` simulates complete Gaussian responses, restores the
original mask, and fits each sample by ML. `boot_dgp = :ml` uses the
original parameters for data generation. `:reml` estimates the generating
parameters by fitting a restricted model to the same measured cells.
The reported point and the interval anchor both come from the original ML fit.

The report gives inverted pivot quantiles and the number of usable
refits. It warns and withholds uncertainty when fewer than half of
the refits succeed.

## 3a. Decisions and Rejected Alternatives

The auxiliary REML calculation forms each unit's covariance from its measured
responses. It profiles the mean by GLS before evaluating the restricted
likelihood. An entirely unmeasured unit contributes no likelihood and
still has its place in the generative stream.

Latent draws follow fitted unit labels and observation draws follow
the full input row map. This matters when the rows of long data were
shuffled or the rows of wide data were reversed.

## 4. Files Touched

The report is in `src/r_api.jl`. The existing Gaussian record refit
helper accepts optional starting values for the bootstrap retry. The
paired checks are in `tools/r_oracle/gaussian_missing_boot`. The native
missing-response tests cover the count threshold and auxiliary refusal.
The paired guide, post-fit reference and README describe the route.

## 5. Checks Run

All 254 paired assertions passed. The pinned and naming-candidate R
fixtures agree byte for byte. Both exact guide examples ran in clean
sessions, with no R or Rscript on the Julia PATH. All 428 neighboring checks passed.

The Julia site rendered 39 pages and verified 25 navigation targets.
The paired guide and post-fit reference include the seed, generating model
and refit count. The local R naming candidate passed its 369-page source audit.

R oracle `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The fixtures exercise rank one and two, both data layouts, a reversed
wide stack, and each generating model. An independent replay checks the
generating likelihood, each simulated truth and refit, and the pivot
inversion. A forced R failure probe and the native Julia report test
distinguish exactly half the refits from fewer than half. The R auxiliary
failure stops before the first ML refit. Empty reports keep the
refit-count column.

## 7a. Issue Ledger

Two scoped cases extend the `predict_missing` entry. There are 938
cases across 178 of 284 inventory keys. Both deletion controls passed.

## 8. Consistency Audit

The point predictions and earlier uncertainty routes passed their
regressions. The post-fit report uses the existing masked ML refit.
The retry passes starting values through the same helper. Existing
callers that omit them keep the same path. The full Julia core and
package suites remain open.

## 9. What Did Not Go Smoothly

A rank-two long refit stopped with gradient 1.09e-6 against a tolerance
of 1e-6. Restarting from the original fit recovered the same likelihood
and reduced the gradient to 2.95e-7. The bootstrap now retries a failed
refit once with those starting values.

## 10. Known Residuals

The checked bootstrap scope is ordinary Gaussian ML fitted responses
with loadings only. Independently fitted engines can derive different
default seeds. Supply a matching seed for paired numerical checks.
Non-Gaussian missing-response prediction remains open.

## 11. Team Learning

Check the generating model separately from the fitting rule and the
interval anchor. Verify the complete observation draw order even when
the report shows only a small subset of the input rows.

Memory receipt: D-392 and the ordinary Julia workflow decision.
Golden Set: wide, reversed wide and shuffled long,
both ranks and data-generation worlds, and both sides of the refit threshold.

## 12. Cross-Product Coverage

The evidence covers seeded bootstrap standard errors, pivot quantiles
and counts for the checked Gaussian latent-factor fits.

`does NOT cover`

Coverage calibration, structured random effects or non-Gaussian
missing-response prediction.
