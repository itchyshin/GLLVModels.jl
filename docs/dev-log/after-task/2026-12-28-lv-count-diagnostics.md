# Diagnostics for count latent predictor formulas

## 1. Goal

Run ordinary Poisson and NB2 latent-predictor fits through the
public diagnostic methods. Keep optimizer success distinct
from a fitted boundary or unavailable standard errors.

## 2. Implemented

The existing Julia diagnostic methods now accept the count
formula fits. `check_gllvmTMB(fit; format=:table)` reports the
checked R columns for fit status, score, observed information,
unit variances and response-specific NB2 sizes. The optimizer
row is Julia's Boolean flag. The native report exposes the
fitted verdict alongside its existing diagnostic fields.

## 3a. Decisions and Rejected Alternatives

The verdict reads the relative score on the fitted objective
and the actual Julia optimizer flag. The NB2 boundary checks
each response's fitted size against 10,000. An explicit
reporting threshold changes the size warnings while the fitted
verdict uses the pinned ceiling. Curvature comes from the same
observed-information calculation as the effect report.

## 4. Files Touched

The count formula diagnostic methods, native tests, paired R
and Julia checks, boundary fixture, Julia diagnostics help and
paired NB2 tutorial, and API ledger.

## 5. Checks Run

All 106 paired assertions passed. Pinned R is
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. Its seven reports
match the corrected R naming candidate byte for byte.
All 213 native and neighboring assertions passed. The clean paired tutorial passed eight checks.
The Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
The Julia site rendered 39 pages and passed 25 navigation targets.
The corrected R candidate's existing 369-page site passed its audit.

## 6. Tests of the Tests

The suite checks an interior fit, skipped standard errors, a
Poisson-limit NB2 fit and a deliberately capped optimizer.
It verifies each response's size warning and tests the numerical
ceiling immediately below, at and above its default.
A custom ceiling changes the warning for one ordinary response
without changing the convergence verdict.

## 7a. Issue Ledger

Two scoped diagnostic cases bring the ledger to 1,069 cases on
200 of 284 pinned keys. Both deletion controls passed.

## 8. Consistency Audit

The same ordinary post-fit method works on the long and wide
examples. Intercept standard errors are read from the fitted
information. Reporting an unavailable interval still permits
finite point values and boundary checks. The existing Julia
diagnostic layout remains available.

## 9. What Did Not Go Smoothly

The native table initially forwarded retained-data keywords
that the formula method did not accept. The native regression
now exercises that path. At the independently fitted NB2
boundary, Julia's smallest information eigenvalue is about
-1.02e-11. Julia reports non-positive-definite curvature and no
fixed standard error. Pinned R reports positive-definite
curvature and a maximum standard error of 0.1645. Both engines
flag the same fitted boundary.

## 10. Known Residuals

The paired diagnostic table covers the checked count formula
models with one numeric latent predictor. The R quadrature
accuracy check, solver-specific codes and other family rows
need separate evidence. Broader fit classes and the full Julia
suite remain open.

## 11. Team Learning

Check the optimizer flag, fitted boundary, and the usability
of standard errors independently. A size warning can be
reproduced even if the two optimizers land at different points
on a nearly flat likelihood.

Memory receipt: D-392.
Golden Set: two layouts, interior and skipped-SE fits, an NB2
boundary with and without SEs, a custom reporting ceiling and
an explicit iteration cap.

## 12. Cross-Product Coverage

Complete rank-one Poisson and NB2 formulas, fitted health,
reported curvature, skipped or unavailable uncertainty, and
response-specific boundary warnings.
<!-- check-after-task.R scope marker: does NOT cover -->
