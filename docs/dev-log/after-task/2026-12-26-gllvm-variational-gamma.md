# Gamma variational fitting with separate response shapes

## 1. Goal

Expose the checked Gamma variational fits through ordinary wide
`gllvm`, with one shape per response as in pinned R.

## 2. Implemented

The explicit variational route fits the Gamma log link at rank one
or two. It returns the evidence lower bound, response log shapes,
score means and conditional posterior SDs. Rank two retains the full
per-unit posterior covariance. The missing-response policy keeps the
prior for an entirely unmeasured unit.

## 3a. Decisions and Rejected Alternatives

Response-specific shapes belong to the explicit variational fit.
The ordinary Julia likelihood and low-level shared-shape variational
defaults keep their established behavior. The Gamma expected density
is exact within the evaluator that pinned R labels GH.

## 4. Files Touched

The Gamma optimizer and shape summary are in `src/va_gamma.jl`.
The ordinary dispatch is in `src/r_api_fit_display.jl`. The public
help and parity guide link to the paired example. The fitted checks
are in `tools/r_oracle/variational_gamma.R` and
`tools/r_oracle/variational_gamma.jl`.

## 5. Checks Run

Pinned R was `217a2e6b3408e050da44018af4387ef4a8a3dc96`. The Julia
base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`. Three paired
fits passed 104 focused checks. Another 378 Gaussian, Lognormal,
Poisson and legacy inner-solver checks passed. The maximum difference
was 1.04e-8 for the ELBO and 4.47e-5 for response shapes. Both exact
tutorials ran and rendered, with a maximum difference of 2.74e-5.
The strict Julia site verified 13 source hashes, 39 pages, 25
navigation targets and the Gamma API link. The existing R pkgdown
variational fit and score reference pages were also checked.

## 6. Tests of the Tests

The tests evaluate the new Gamma objective at the retained R parameters.
Automatic differentiation checks conditional and point-model gradients
separately. A large-shape derivative test exercises the stable density
branch. The prior score and SD checks use an entirely missing unit.

## 7a. Issue Ledger

Fourteen scoped cases bring the ledger to 445 verified cases across
105 of 284 pinned entries. There are 179 entries without scoped checks.
Removing a pinned export or method still fails the inventory test.

## 8. Consistency Audit

The table retains the shape on its fitted log coordinate and the
tutorial converts it to its natural scale. Score labels follow training
unit IDs. The explicit positional format aligns with R. The calculated
posterior SD uses the full Cholesky row.

## 9. What Did Not Go Smoothly

A shared Gamma shape at the retained R parameters lowered the bound
by 33.45 even after refitting the shared value. The native shared-shape
solver therefore could serve as a separate comparison but could not
supply the paired result.

## 10. Known Residuals

Other variational families and fixed-effect VA-Wald remain open.
Pinned NB2 uses distinct sizes by response. Its shifted softplus
objective agrees at the fitted rank-one and rank-two reference
coordinates in scratch checks. Independently optimized scratch
fits matched within 6.26e-8. A separate high-precision check passed
24 tests of the shifted log-Gamma term and its size derivative.
The ordinary NB2 variational fit remains open.

## 11. Team Learning

A shared family name can conceal a different parameter layout.
Compare the response-scale parameter vector and the objective
separately from the latent covariance.

Memory receipt: D-392 and the GLLVM Gamma variational agent log.
Golden Set: distinct shapes, both ranks, retained masks, independent
derivatives and the prior for the wholly unmeasured unit.

## 12. Cross-Product Coverage

Wide Gamma-log models at ranks one and two, complete and masked
data, response-specific shapes and conditional posterior scores.

`does NOT cover`

Other remaining variational families, VA-Wald inference, final
two-site acceptance or interval calibration.
