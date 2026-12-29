# Wide zero-truncated NB2 variational fitting

## 1. Goal

Fit the same positive-count NB2 variational model in
ordinary Julia `gllvm` and pinned R `gllvmTMB`.

## 2. Implemented

Use `truncated_nbinom2()` with `integration = :va` for a
wide fit with one or two latent variables. The fit estimates
one size per response, retains a full rank-two score
covariance and uses the standard-normal prior for an
unmeasured unit. The log link models the underlying NB2 mean.

## 3a. Decisions and Rejected Alternatives

The wide variational fit uses response-specific sizes. The
existing likelihood fit retains its own defaults. Use the
truncated conditional likelihood to include measured ones
and reject zeros. Evaluate the small-rate normalization before
taking differences that would cancel numerically.

## 4. Files Touched

`src/va_truncnb2.jl` evaluates the conditional objective and both
scores. The public dispatch reuses the positive-count parser
and the profiled variational solver. The API and paired tutorial
use the ordinary `gllvm` entry. The paired tests and native
variational tests share the scalar high-precision checks.
The derivation and the pinned R source are in
`docs/dev-log/decisions/2026-12-26-gllvm-variational-truncnb2.md`.

## 5. Checks Run

Pinned R was `217a2e6b3408e050da44018af4387ef4a8a3dc96`. The Julia
base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Five paired fits passed 341 focused checks. Another 765 distinct
native and neighboring checks passed. The largest paired ELBO
difference was 3.83e-8. Across the three informative fits, the
largest absolute size difference was 8.34e-5. Both exact tutorial
blocks ran and rendered, with a maximum difference of 2.12e-5.
The strict Julia build verified 17 source hashes, 39 pages and
25 navigation targets, including the new API link. Existing R
family, variational fit and score reference pages were checked.

## 6. Tests of the Tests

The checks separate objective agreement from fitted-size agreement.
The objective and its derivatives were checked at R's retained
parameters. The strong-size comparison uses the preset tolerance.
The two weak-size probes still check the objective, fitted grid,
posterior scores and loading covariance. Independent high-precision
arithmetic and automatic differentiation check the size and rate
scores far from the fitted coordinates.

## 7a. Issue Ledger

Sixteen additional scoped cases bring the ledger to 517 verified
cases across 106 of 284 entries. The unscoped count is 178.
The export and S3 deletion controls still detect incomplete keys.
Weakly identified fitted sizes remain open in DS16.

## 8. Consistency Audit

The point table reports the fitted log size in response order.
The guide converts it to the natural scale. Julia retains training
unit IDs and can expose the pinned positional view. The summary
keeps the fitted grid count distinct from the number of measured
cells. The low-level likelihood retains its boundary behavior.

## 9. What Did Not Go Smoothly

The earlier fixtures had weakly identified sizes. The largest
absolute differences there were about 0.0130 and 0.00811. The
same fits agreed on the ELBO within 3.01e-8. One response had a
fitted size near 308. A tighter R optimizer setting also failed
its health gate on one attempt. A second run with relative
tolerance 1e-12 reduced the rank-two size difference to 6.94e-4.
The rank-one difference stayed near 0.0133. Its highest-size response
had log-size curvature 0.00803 with nuisance coordinates fixed.
The default comparison stays open for both fixtures.

## 10. Known Residuals

The numerical disagreement on weakly identified sizes remains
open. The full package suite and final two-site acceptance are
also open. Separately, four Student-t scratch fits verified
fixed and estimated degrees of freedom at ranks one and two.
Their ordinary Julia entry and fit table still need implementation.

## 11. Team Learning

Compare size on the natural scale and the objective at retained
parameters. Near the Poisson limit, the likelihood can change
very little over materially different absolute sizes.

Memory receipt: D-392, D-308 and the GLLVM zero-truncated NB2 agent log.
Golden Set: measured ones, zero refusal, retained masks, the full
posterior covariance, and size and mean scores at small rates.

## 12. Cross-Product Coverage

Wide zero-truncated NB2 variational fits at ranks one and two,
complete or masked data, informative size estimates and
conditional posterior scores.

`does NOT cover`

Equality of weakly identified sizes, other variational families,
fixed-effect VA-Wald, interval calibration or final site acceptance.
