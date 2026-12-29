# Ordinary Gaussian total unit-variance profiles

## 1. Goal

Expose the checked gllvmTMB total unit-variance profile through
ordinary Julia fits and verify the long and wide workflows.

## 2. Implemented

`profile_ci_total_variance(fit; tier=:unit)` reports the fitted unit
loading variance plus the unique diagonal for each selected response.
The observation residual contributes to the Gaussian likelihood.
The wide formula also accepts an explicit missing-response policy with
a unit diagonal and uses only the observed cells in the likelihood.

## 3a. Decisions and Rejected Alternatives

The reported interval uses penalized likelihood refits and the pinned
root tolerance of 0.005 on log variance. Julia optimizes the selected
log variance directly, with a working coordinate scaled to the
pinned penalty. The existing positional Julia profile keeps its
definition and defaults. See the total-variance decision note for
the parameterization.

## 4. Files Touched

The public adapter and masked fit admission are in
`src/r_api_total_variance_profile.jl` and `src/r_api.jl`. Paired scripts
live in `tools/r_oracle/total_variance_profile.R` and its Julia twin.
The parity guide shows the checked wide and retained-long calls.

## 5. Checks Run

All 89 paired assertions and 4,335 neighboring checks passed. The
pinned R and response-naming candidate fixtures matched byte for
byte. The exact guide examples ran in fresh processes. Their largest
point difference was 1.98e-6 and the largest endpoint gap was 0.002502
on the log-variance scale. The local R reference page was present.
The local Julia site passed 39 rendered pages and 25 navigation targets.
The rendered parity page contains the four checked calls.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at f2655ddc089f1619e3d5a03acbbef1c1f2571f16
plus local changes.

## 6. Tests of the Tests

Check the cached masked likelihood against a direct calculation at the
fit and after moving the parameters. Select responses out of order,
repeat one index and request an empty selection. Verify both a
shared rank-zero diagonal and response-specific positive-rank cases.

## 7a. Issue Ledger

Two scoped cases bring the inventory to 1,149 cases on 226 of 284
entries. The name checker and both deletion controls passed.
The closing-run inference PR remains untouched.

## 8. Consistency Audit

The default request returns all fitted responses in order. The
wide, retained-long and masked comparisons use the same target and
output fields. The native positional profile passed its existing
122-check regression. Broader suite verification remains open.

## 9. What Did Not Go Smoothly

The initial endpoint check assumed tighter agreement than the pinned
root tolerance. Tracing R identified finite penalized refits it kept
despite the optimizer's nonconvergence flag. The checked Julia
endpoints fall within the pinned tolerance. The fitted likelihood and
point estimates were checked independently at tighter tolerances.

## 10. Known Residuals

The paired route requires a Gaussian per-response fit with a positive
fixed observation residual and a unit diagonal. Other tiers and
model classes remain open. The interval report retains `route-only`.

## 11. Team Learning

Compare the quantity held fixed in the refit, the evaluated likelihood
and the endpoint interpolation separately. A public fit can match the
likelihood closely while the profilers terminate at different points
within their tolerance.

Memory receipt: D-392 and the local 2026-12-28 AGENT_LOG entry.
Golden Set: retained long, complete wide, masked rank two, shared
rank-zero diagonal, repeated selectors and absent-tier refusal.

## 12. Cross-Product Coverage

The measured comparisons cover the listed Gaussian fits and layouts.
The gate label `does NOT cover` applies to other families, other tiers
and interval calibration.
