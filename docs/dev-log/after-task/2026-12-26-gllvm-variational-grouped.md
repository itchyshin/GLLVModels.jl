# Grouped and missing binomial responses in variational fits

## 1. Goal

Use the ordinary wide Julia fit for the grouped and partially measured
rank-one binomial cases admitted by pinned R.

## 2. Implemented

`gllvm(...; integration = :va)` accepts both bare binary columns and
grouped count pairs. The explicit missing-response include policy
retains the full grid and masks unmeasured cells. Under the default
drop policy, wholly unmeasured units are removed and a remaining
incomplete grid is refused. The result reports measured cells
separately from the count of fitted positions.

## 3a. Decisions and Rejected Alternatives

The variational and likelihood paths use the same wide count parser.
The fitted objective and the posterior both receive the same trial
matrix and observation mask. The low-level fit defaults and ordinary
likelihood route keep their established behavior.

## 4. Files Touched

`src/r_api.jl` and `src/r_api_fit_display.jl` contain the public route.
The paired checks are `tools/r_oracle/variational_grouped.R` and
`tools/r_oracle/variational_grouped.jl`. The parity guide has a new
worked example linked from the Julia API reference.

## 5. Checks Run

Pinned R was `217a2e6b3408e050da44018af4387ef4a8a3dc96`. The Julia base
was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`. Seven paired fits
passed 110 Julia checks, and the preceding variational post-fit
regression passed 72 checks. The grouped likelihood regression
passed another 42 checks after refreshing its pinned fixtures. The
largest ELBO difference was 5.44e-9.
The largest aligned posterior quantity difference was 1.25e-5.
Both exact tutorials ran and rendered with a maximum difference of
1.84e-6. The strict Julia site verified seven source hashes, 39
rendered pages, 25 navigation targets and the grouped guide link.
The existing R variational and missing-policy references were checked.

## 6. Tests of the Tests

A malformed trial fixture changes the success count in the response
that supplies an explicit total. Both engines refuse it. The fitted
scores check row identities after dropping an entire unit. On the
same unit with explicit retention, the score and SD are at the prior
values within R's numerical tolerance.

## 7a. Issue Ledger

Ten cases bring the ledger to 384 verified cases across 105 of 284
pinned entries. There are 179 entries without a scoped case. Deleting
an export or S3 method still fails the inventory check.

## 8. Consistency Audit

The number of trials enters the conditional density. The number of
measured cells enters the summary. The size of the retained grid
enters `nobs()`. The example with two masked cells checks 478 measured
responses and 480 fitted positions.

## 9. What Did Not Go Smoothly

The first drop-policy assertion expected a wholly missing unit to
make R refuse the fit. R dropped the unit and fit the remaining grid.
The initial invalid-total test changed a separate success/failure
pair, which was still valid. The corrected test changes the column
whose denominator is explicit.

## 10. Known Residuals

Pinned R admits rank two and refuses rank three at its variational
admission fence. A scratch rank-two fit on grouped data with three
masked cells matched the pinned ELBO within 3.24e-9 and implied
covariance within 1.17e-5. An analytic-gradient prototype independently matched
automatic differentiation within 1.74e-14 and the fitted ELBO within
3.25e-9. The public rank-two variational fit stays open, as do the other families and VA-Wald work.

## 11. Team Learning

Compare predicted or extracted values with the exact fitted model
state. The DRM lane found a separate R adapter that could be missed
by testing raw payloads alone. Here, fitted scores and measured counts
are checked through the public post-fit calls.

Memory receipt: D-392 and the GLLVM grouped variational agent log.
Golden Set: explicit include, whole-unit drop, partial-grid refusal,
distinct counts and the prior distribution for an unmeasured unit.

## 12. Cross-Product Coverage

The checked wide binomial model uses rank one and the seven-node
Gauss–Hermite objective. Test cases cover complete and incomplete
data, zero trials, grouped and mixed count columns and direct
Bernoulli measurements.

`does NOT cover`

Public full-covariance rank-two fitting, other variational families,
VA-Wald intervals or final two-site acceptance.
