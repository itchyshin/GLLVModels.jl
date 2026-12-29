# Diagonal random-slope owner replay

## 1. Goal

Explain the two failing recovery assertions on GLLVModels PR #2065
and test the same fitted estimand against pinned gllvmTMB.

## 2. Implemented

Replayed the original PR test in a detached checkout of
`7722752fbf87152b9984d97f887ac60dcab15ec9`. A separate reference
formed dense observation covariances, profiled the fixed effects by
generalized least squares, and optimized the variance coordinates.

## 3a. Decisions and Rejected Alternatives

Keep the code and fixture with #2065 and carry both failures forward.
The fit can be checked against its actual likelihood optimum. Recovery
of the generating coefficients is a separate simulation question.

## 4. Files Touched

The public workflow ledger and engineering log record the findings.
The local scripts, exact fitted data, and terminal logs are in
`../gllvm-runtime/slope-ci-owner-diagnostic-1230/`. Neither package's
implementation changed.

## 5. Checks Run

The unmodified owner test produced 166 passes and two failures in
the same assertions as the failed CI shard. The independent dense
profile passed 12 checks. Its fitted likelihood matches the owner
fit to 5.69e-13, and the largest SD difference is 1.50e-8.
Both R builds produced identical reports. The largest R and Julia
slope interval difference is 7.35e-6 on the SD scale.

## 6. Tests of the Tests

The first failed assertion compares a matrix of SDs with the
generating values. The norm of the error is 0.3470 against 0.25.
One fitted intercept SD is 0.6403 versus a generating value of 0.9.
The second assertion compares fixed intercepts. Its error norm is
0.3534 against 0.30, while the largest elementwise error is 0.2514.
A separate dense fit reproduces the fitted intercepts and SDs.

## 7a. Issue Ledger

Leave both keys with #2065. The tested Julia draft uses the matrix
fitter and computes SD or log-SD intervals. R reports the slope rows,
offers variance-scale intervals, and prints a dedicated uncalibrated
report. The ordinary Julia formula route and printer parity remain open.

## 8. Consistency Audit

Both R fits use the diagonal augmented tier alone, with 960 and 648
measured cells. The likelihood difference from the Julia fit is below
1.76e-8. R tests the variance endpoints by squaring its SD endpoints.
The registered printer explicitly labels the intervals uncalibrated.

## 9. What Did Not Go Smoothly

The first dense search tried log variances that produced a numerically
singular covariance. Backtracking with an interior search bound
reproduced the same solution on both fixtures. R's current
`indep(1 + x | unit)` wrapper refuses the augmented design, so the
verified R fit uses the compatibility formula `unique(1 + x | unit)`.
That limitation is checked independently on both R builds.

## 10. Known Residuals

Owner work remains on the recovery assertions, the public formula entry
point, and the report contract. The parity candidate still needs its
integrated package and site checks.

## 11. Team Learning

On a single simulated dataset, compare the fitted likelihood and
uncertainty algebra independently from recovery of the generating
values. A matrix-wide recovery assertion can fail even when each
coefficient falls inside its individual bound.

## 12. Cross-Product Coverage

This work covers an isolated owner matrix implementation and the pinned
R diagonal Gaussian model. It does NOT cover an integrated Julia
formula, a Julia printer, or calibrated interval coverage.
