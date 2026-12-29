# Wide NB1 variational fitting with response-specific dispersion

## 1. Goal

Fit the pinned wide NB1 model through ordinary `gllvm` at latent
ranks one and two. Compare the fitted dispersions and conditional
scores on complete and masked data.

## 2. Implemented

Use `nbinom1()` with `integration = :va`. The fitted count
variance is `μ * (1 + φ)`, with a separate dispersion for each
response. The summary stores `log_phi_nbinom1` in response order.
Measured zero enters the likelihood. With the include policy,
missing cells stay in the grid and wholly unmeasured units keep
their prior scores.

## 3a. Decisions and Rejected Alternatives

The fit uses the existing `NB1()` marker and the pinned
seven-node quadrature. The negative-binomial size is `μ / φ`
at every node. Changing the conditional mean therefore changes
the size too. The analytic score propagates both effects.

## 4. Files Touched

The ordinary variational dispatch and new `src/va_nb1.jl` kernel
share the count input and profiler. The paired fixtures,
high-precision test, API reference, parity guide, README and
math note cover the fitted parameters and count support.

## 5. Checks Run

Three paired fits passed 86 checks. The 48 numerical checks
covered the scores, Poisson limit and nearly zero size. Another
1,306 distinct adjacent checks passed. The largest paired ELBO, dispersion and conditional score SD
differences were 7.46e-9, 2.05e-5 and 3.51e-5. Both exact
tutorial blocks ran and rendered. Their largest reported
difference was 2.05e-5. The strict Julia site verified 18 source
hashes, 39 pages, 25 navigation targets and the public guide link.
The existing R family, fit and score reference pages were checked.
The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`
and main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.
The cached R variational template matched the pinned source.

## 6. Tests of the Tests

The numeric reference sums the unnormalized rising product
in 256-bit precision. It differentiates that calculation by
finite differences, independently of the analytic parameter
scores. The paired fixture also compares the objective and
outer gradients at retained R coordinates.

## 7a. Issue Ledger

Fourteen new cases bring the ledger to 565 across 108 of 284
inventory entries. Another 176 entries have no scoped case.
The export and S3 deletion controls both detected missing keys.

## 8. Consistency Audit

Both tutorials use `responses(...)` and `unit`. The guide gives
the variance function and distinguishes the point dispersion
from the conditional score SD. The established native NB1
fitter remains available with its previous defaults.

## 9. What Did Not Go Smoothly

At tiny dispersion the negative-binomial log-dispersion score
subtracts two nearly equal terms. The kernel evaluates that
difference as a small-dispersion series before multiplying by
the mean. At tiny size it uses the leading factor of the
rising product directly. The independent checks cover both.

## 10. Known Residuals

The evidence covers the log-link variational count fit. Broader
R descriptor behavior, the other pending variational families,
fixed-effect VA-Wald, the full package suite and final two-site
acceptance remain open.

## 11. Team Learning

When shape depends on the predictor, compare scores with
respect to the predictor and the dispersion independently.
Matching the fitted objective at one point can miss either
derivative.

Memory receipt: D-392 and the GLLVM NB1 variational agent log.
Golden Set: measured zero, response-specific dispersion, missing
positions, ranks one and two, and both size limits.

## 12. Cross-Product Coverage

Wide NB1 log-link variational fits at ranks one and two with
complete or masked counts and conditional score posteriors.

`does NOT cover`

Nonlog descriptors, alternate variational estimators, fixed-effect
VA-Wald or full two-site acceptance.
