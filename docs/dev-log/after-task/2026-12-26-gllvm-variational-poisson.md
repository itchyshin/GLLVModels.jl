# Wide Poisson variational fitting

## 1. Goal

Expose the pinned R Poisson variational fit in the ordinary Julia
workflow at ranks one and two, including retained missing responses.

## 2. Implemented

`gllvm(...; family = Poisson(), integration = :va)` exposes the fitted
ELBO, point summary, scores, loadings and conditional posterior SD.
The two-axis solver uses the exact Poisson expected log density and
a full variational covariance for each unit. The one-axis route
retains the posterior from the existing Poisson site solver.

## 3a. Decisions and Rejected Alternatives

Binomial and Poisson share the same rank-two posterior optimization.
Their expected log densities use separate formulas. The pinned R
GH tier remains the reporting label, including for the exact Poisson
expectation. Unit weights are neutral on the checked route.

## 4. Files Touched

The fitting dispatch and variational summary are in `src/r_api.jl`
and `src/r_api_fit_display.jl`. The two-axis solver lives in
`src/va_rank_two.jl`. The Poisson site posterior comes from
`src/families/variational.jl`. The exact fitted checks are
`tools/r_oracle/variational_poisson.R` and
`tools/r_oracle/variational_poisson.jl`.

## 5. Checks Run

Pinned R was `217a2e6b3408e050da44018af4387ef4a8a3dc96`. The Julia
base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`. All 103 focused
checks and 391 adjacent checks passed. The largest paired differences
were 9.48e-9 for the ELBO, 2.40e-6 for implied response covariance,
3.70e-5 for aligned scores and 6.10e-6 for posterior SD. Both exact
tutorials ran and rendered with a maximum difference of 8.08e-7.
The corrected strict Julia site checked nine source hashes, 39 pages,
25 navigation targets and the Poisson tutorial reference. The existing
R fit and score references were checked.

## 6. Tests of the Tests

The checks compare the fitted objective with the same Julia objective
evaluated at R's retained posterior coordinates. Independent
differentiation checks the conditional score gradient on measured,
partially observed and wholly unmeasured units. An extreme finite
weight vector checks that numerical overflow cannot look neutral.

## 7a. Issue Ledger

Fourteen scoped cases bring the ledger to 408 verified cases across
105 of 284 pinned entries. There are 179 entries without a scoped
check. The extreme-weight difference has its own open gate for owner
review.

## 8. Consistency Audit

Measured zeros enter the Poisson objective. The retained fit reports
1,050 grid positions and 1,041 measured cells. The wholly unmeasured
unit has prior mean zero and marginal SD one on each axis.

## 9. What Did Not Go Smoothly

The initial legacy test environment lacked a direct SpecialFunctions
dependency. A scratch environment reused the pinned manifest and
allowed the unchanged legacy tests to run. The first Julia site build
was stopped after an overflow check prompted a small source change.
The final focused suite used the corrected guard.

## 10. Known Residuals

Pinned R treats maximum finite-double weights as unit weights under
its approximate equality check, then fits the unweighted model.
Julia refuses these inputs. The difference remains open for the owner.
Gaussian probes matched the exact marginal objective on identifiable
rank-one and rank-two cases. The two-response rank-one R fit gave
different shared covariances under different optimizers despite
agreeing on the marginal covariance and objective. The existing Julia
per-response fitter refuses that unidentified design.

## 11. Team Learning

The exact expectation and the reported evaluator label should be
checked independently. The shared Poisson and Binomial optimizers
preserve their separate likelihood formulas. The DRM lane received
the results on retained masks, prior scores and neutral weights.

Memory receipt: D-392 and the GLLVM Poisson variational agent log.
Golden Set: measured zeros, exact expected count density, explicit
missing policy, marginal SDs and checked weights.

## 12. Cross-Product Coverage

Complete and masked rank-one Poisson, masked rank-two Poisson with
full covariance and measured zeros, unit weights and the checked
post-fit accessors.

`does NOT cover`

Other variational families, extreme-weight parity, fixed-effect
VA-Wald uncertainty or final two-site acceptance.
