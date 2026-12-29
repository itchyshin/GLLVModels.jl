# Training prediction standard errors for Gaussian relationship fits

## 1. Goal

Compare ordinary Julia training prediction uncertainty with the pinned R
method on complete Gaussian relationship fits.

## 2. Implemented

Training `predict` and `fitted` with `se_fit = true` return standard errors
from the fitted fixed-effect covariance. Tables retain the fitted row order.
The R table uses the `se.fit` column name.

## 3a. Decisions and Rejected Alternatives

Invert the observed information for the full fitted likelihood and take
the fixed coefficient block. This uses the same parameter set as the fit and
propagates uncertainty from estimating covariance parameters. Hold the
estimated source effects fixed when projecting onto the prediction rows.

## 4. Files Touched

Updated the Gaussian source prediction method, the ordinary source prediction
regression, paired R and Julia oracle scripts, the structured prediction
guide, and the parity and check ledgers.

## 5. Checks Run

All 192 paired and 27 native Julia assertions passed. The largest training
SE gap was 1.61e-8 across eight fit pairs. The three R replays produced 16
byte-identical tables. The copied guide matched 256 fitted rows with a
maximum point difference of 6.46e-7 and an SE difference of 8.02e-7.
The reader-surface check and exact standalone HTML code audit passed.

## 6. Tests of the Tests

The R oracle projects the named fixed-effect covariance block through the
actual fitted design and checks it against the public prediction method.
Both Julia layouts compare the original response and unit keys, point estimates
and SEs. The long inputs are reversed to exercise report order.

## 7a. Issue Ledger

The inventory now has 1,352 scoped cases across 275 of 284 keys. The
new records cover the training prediction and fitted methods on these
Gaussian relationship models. Both ledger deletion controls passed.

## 8. Consistency Audit

The paired runs cover both response and link means and both conditioning
choices. The training SE follows the existing point row order. The standard
error remains the same when the point predictor excludes the source effects.

## 9. What Did Not Go Smoothly

The default shared R library refused the canonical long formula. Inspection
of the installed parser showed older code. The isolated naming build has
the same R and C++ sources as the active naming checkout and accepts the
formula. The older shared library also reproduced the tables under legacy
syntax.

## 10. Known Residuals

Fresh rows retain point predictions. Penalized fits still refuse uncertainty.
The final integrated test and site runs remain pending.

## 11. Team Learning

When a formula behaves differently with identical package version text,
compare the loaded parser and the source used to build it. The R runtime
path can matter even when the worktree and oracle pin are unchanged.

## 12. Cross-Product Coverage

This comparison uses pinned native R and local naming builds. It does NOT cover
R JuliaCall, missing-response source inference or sampling uncertainty of the
conditional modes.
