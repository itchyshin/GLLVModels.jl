# Fixed-effect covariance and intervals for wide variational fits

## 1. Goal

Match pinned R fixed-effect covariance and Wald intervals
through ordinary Julia post-fit calls on the checked routes.

## 2. Implemented

Julia retains the fitting data and measured-cell mask for the
supported wide fits. `vcov(fit)` returns the named fixed-effect
matrix. `confint(fit)` defaults to 95% Wald intervals, with
numeric or named coefficient selection in the requested order.
Both accessors can report the inference route and its
uncalibrated status.

## 3a. Decisions and Rejected Alternatives

The complete Gaussian posterior lets the Gaussian and Lognormal
fits use the marginal likelihood Hessian. The Poisson and
binomial fits instead use one Hessian block per unit. In either
calculation the covariance accounts for estimating the latent
loadings. The Gaussian calculation also accounts for the
estimated residual variances. Pinned R and Julia both refuse
latent-score SDs for logit JJ, although fixed-effect intervals
are available for the checked fit.

## 4. Files Touched

`src/r_api_fit_display.jl` and `src/va_wald.jl` retain the fit
inputs and implement the accessors. The paired scripts
`tools/r_oracle/variational_wald.R` and `.jl`, the API help,
guide, README, decision note and acceptance ledger document
and test the new calls.

## 5. Checks Run

Eleven separately fitted R and Julia pairs passed 119 checks.
The maximum differences were 5.86e-8 for covariance entries and
1.92e-6 for interval endpoints. The existing variational suite
passed 687 adjacent checks. The exact paired examples ran in
fresh R and Julia sessions and rendered. Their maximum
difference was 7.10e-7 across 40 compared values.

The strict local Julia build verified 25 source hashes,
39 pages, 25 navigation targets and the new method help.
The existing R reference lists both variational methods.

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`,
the Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`,
and reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The earlier curvature probes put the two engines at the same
fitted coordinates before comparing independent optima.
The paired public-call checks verify names, repeated selection,
confidence level and metadata alongside numerical comparisons.
They also mutate the original input table and confirm that the
fit still gives the same covariance.

## 7a. Issue Ledger

Nine cases bring the ledger to 634 across 112 of 284 keys.
The export and S3 deletion controls passed. Another 172 keys
have no scoped case. DS25 records the supported inference
routes, and DS11 remains open for the broader suite.

## 8. Consistency Audit

The tutorial uses `responses(...)` and `unit`. The fitted
coefficient labels preserve the R `trait` prefix used for
coefficient selection. The README, help and guide use the
ordinary Julia namespace.

## 9. What Did Not Go Smoothly

The conditional score and fixed-effect interval checks needed
separate admission rules. The checked JJ fit passes the latter
and refuses the former in both engines.

## 10. Known Residuals

Other variational families and interval targets remain open,
along with the full package suite and final two-site acceptance.

## 11. Team Learning

Compare Hessians first at the same fitted coordinates. The
remaining difference after refitting can then be interpreted
against optimizer tolerances. The DRM lane received the
fixed-effect and score-uncertainty distinction.

Memory receipt: D-392 and the GLLVM variational fixed-effect inference agent log.
Golden Set: complete and masked Gaussian and Poisson, masked
Lognormal, three binomial GH links, explicit logit JJ and
selected 90% intervals.

## 12. Cross-Product Coverage

Wide intercept-only rank-one and rank-two Gaussian and Poisson,
masked rank-two Lognormal, and the checked rank-one and rank-two
binomial models. Both complete and partially measured units are
represented.

`does NOT cover`

Calibration, further families and interval targets, and final
two-site acceptance.
