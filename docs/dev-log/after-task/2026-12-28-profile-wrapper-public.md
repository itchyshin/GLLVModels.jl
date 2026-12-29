# Ordinary Gaussian keyword likelihood profiles

## 1. Goal

Provide the checked R-style profile calls on ordinary fitted Gaussian
models with retained measurements and designs.

## 2. Implemented

The keyword profile accepts a fixed coefficient by packed index or
block and occurrence, residual log-SD, and a linear contrast of these
coordinates. The search offers a working-scale range, likelihood
step and likelihood budget. A transformation applies to the fitted
estimate and available endpoints. Wide fits retain the required data
by default. Long fits use `keep_data = true`.

## 3a. Decisions and Rejected Alternatives

Each profile point fixes one linear contrast and refits the remaining
Gaussian likelihood coordinates. The bounds interpolate on signed
square-root deviance from observed crossing points. Search limits can
leave either endpoint missing. The native positional trace remains
available for the workflows that use its curve and term metadata.

## 4. Files Touched

The keyword route is in `src/r_api_profile_wrapper.jl`. The paired
oracle and package tests check the public dispatch. The README,
confidence interval reference and paired guide show the selector,
residual transformation and contrast calls. The numerical decision
note records the pinned implementation and its interpolation convention.

## 5. Checks Run

All 111 paired assertions and 28 Julia regressions passed. The original
and naming-candidate R fixtures matched byte for byte. Both guide code
blocks ran in fresh processes. The largest guide estimate or endpoint
gap was 2.77e-7. The local Julia site passed 39 rendered pages and 25 navigation targets. The profile help and guide render.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local changes.

## 6. Tests of the Tests

Check the absolute index against its block selector. Enforce the R
fixture's packed loading count before comparing ranks. Exercise one
missing endpoint separately from two missing endpoints. Request a
smaller step, a restricted range and a small likelihood budget.
The retained-long comparison runs against its own R profile.

## 7a. Issue Ledger

One scoped case brings the inventory to 1,155 cases on 229 of 284
keys. The pinned name inventory and both deletion controls passed.

## 8. Consistency Audit

Fixed means, the residual scale and the tested mean contrast match
in the checked models. Search-limit tests distinguish an unavailable
crossing from an estimated endpoint. The independent Gaussian
likelihood probe located the cutoff and confirmed that the R grid
interpolation can move the reported endpoint.

## 9. What Did Not Go Smoothly

An initial R fixture labeled rank two had reused the rank-one
formula. The generator now passes the actual rank to the formula
and asserts the matching parameter count. The corrected comparisons
pass at the original tolerance.

## 10. Known Residuals

A rank-two probe showed opposite signs for one fitted loading
axis despite implied covariance agreement within 6.16e-7. Signed
loading targets require a shared orientation for a coordinate
comparison. Masked fits, asymptotic profile limits and the full
package suite remain open.

## 11. Team Learning

Compare the fitted coordinate layout before comparing the profile.
The range rule can be checked with one valid endpoint on the other
side, which catches a blanket failure on restricted searches.

Memory receipt: D-392 and the local 2026-12-28 AGENT_LOG entry.
Golden Set: ranks zero through two, retained long data, named and
absolute selectors, transforms, contrast, and missing endpoints.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to signed loading orientation,
non-Gaussian fits, incomplete response grids, asymptotic limits
and calibration of profile coverage.
