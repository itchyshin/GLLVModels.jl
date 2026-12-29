# Fixed-mean profiles for known-SD Gaussian units

## 1. Goal

Check ready targets and likelihood-ratio intervals against pinned R
for the complete known-SD Gaussian dependent unit fit in both layouts.

## 2. Implemented

`profile_targets` lists the fitted means and packed loading coordinates.
Only the means are ready on these fits. `confint` defaults to a profile
interval on this known-SD route and also supports explicit Wald intervals.
The profile accounts for the fitted unit covariance and the remaining means.

## 3a. Decisions and Rejected Alternatives

When the variance floor is inactive, the profile has a closed-form
likelihood-ratio distance. At the floor, singular values of the
augmented data factor preserve real small directions. The solver
updates the covariance and nuisance means, then verifies stationarity.
Julia solves the likelihood cutoff directly. The R report interpolates
its sampled profile. Loading coordinates use Julia's nonnegative
diagonal convention, and their implied covariance is checked separately.

## 4. Files Touched

The new dispatches are in the dependent Gaussian fit file. Paired
R and Julia checks exercise both layouts and the selected endpoints.
A native test is registered by automatic discovery. The parity guide
shows the ready targets and both interval methods.

## 5. Checks Run

The paired suite passed 264 assertions. Five native controls passed
on constant, near-collinear and two-unit rank-one data. The neighboring
fit-health and native Gaussian interval suites passed 426 and 20 checks.
The largest difference from a pinned R profile endpoint was 7.75e-5.
The boundary likelihood was also checked at six moved points
using an independent dense calculation.

The clean guides matched four ready estimates and four interval
endpoints within their checked tolerances. The source hashes, 39 Julia pages, 25 navigation targets and
existing 369-page R candidate audit passed.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The R oracle checks a binding variance floor separately from an
interior fit and a fit without stored standard errors. The moved
profile points test the nuisance solve independently from the
reported interval. The 99.99% two-unit regression checks the final
likelihood cutoff. A tiny independent direction checks the stable
factorization at a variance floor.

## 7a. Issue Ledger

Two cases record fixed-mean intervals and target readiness.
The inventory now has 984 scoped cases on 186 of 284 keys.
Both deletion controls detected their missing key. Another 98 keys
still lack scoped cases.

## 8. Consistency Audit

Ready-only selection keeps the fixed means and original target keys.
The full table displays rotation-ambiguous loadings and their
covariance agrees with pinned R. Existing Gaussian Wald and profile
methods passed their focused regression. Julia retains the fixed-mean
Wald calculation when R would need to compute a missing SE report.

## 9. What Did Not Go Smoothly

A direct Gram matrix loses a small variance direction near
collinearity. The augmented factor avoids that error. The first
conditional update also stalled on a high confidence trial. The
accelerated nuisance solve now verifies the score before accepting
a profile value.

## 10. Known Residuals

Packed loading profiles, random-effect uncertainty and omitted-scale
fits remain open. Pinned `confint_inspect` was probed next, including
missing Wald bounds after skipping SEs. All 92 curve values then matched the Julia likelihood helper within
9.65e-9. Its public Julia report and figure remain open. The project-wide suite and release checks are still owed.

## 11. Team Learning

Check the likelihood at a shared coordinate before comparing
reported intervals. A difference from endpoint interpolation can
coexist with matching Gaussian likelihood calculations.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: wide and reversed long fits, covariance floor, omitted R
SEs, signed loadings and a high-confidence numerical control.

## 12. Cross-Product Coverage

The paired fixtures use complete unweighted Gaussian data with a
positive observation SD and one response vector per unit.

Does NOT cover incomplete training data, likelihood weights,
estimated observation SD or other covariance structures.
