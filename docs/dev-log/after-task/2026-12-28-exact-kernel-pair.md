# Exact Gaussian paired kernels through the formula interface

## 1. Goal

Match the pinned R exact marginal with two named rank-one kernels
and zero observation SD through Julia's ordinary formula fit.

## 2. Implemented

Ordinary `gllvm` accepts two named rank-one kernels with unique
variances and optional known sampling covariance. It uses the
unridged exact marginal. The fitted object keeps the solver
success and the boundary verdict separately. Ordinary extractors
report kernel covariance, fixed-effect uncertainty and predictions
on the checked layouts.

## 3a. Decisions and Rejected Alternatives

Optimize the unique variances on their natural scale under a lower
bound of zero. The earlier exponential parameterization selected a
different minimum on the pinned fixture. Named covariance comparisons
use loading products, so either column sign gives the same estimate.
The exact training prediction uses fixed means as pinned R does.
Fresh prediction explicitly requests fixed means.

## 4. Files Touched

The ordinary formula dispatch and a separate exact fit wrapper,
paired scripts, native controls, the parity guide, two reference
pages and the downloadable synthetic dataset.

## 5. Checks Run

298 paired checks, eight native controls, 262 neighboring checks
and 15 clean guide checks passed. The largest named covariance gap
was 3.25e-5. The bounded case agreed with pinned R likelihood to
6.2e-10 in the optimizer pilot. The local build audited 39 Julia
pages, 25 navigation targets, both formulas and the downloadable
data. The existing 369-page R candidate passed its audit.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The covariance control independently forms the dense observed
matrix from the fitted kernels and the supplied sampling covariance.
The fit refuses an invalid sampling matrix and inseparable kernels.
The paired fit reverses one provider's row and column labels and
compares both observed row orders. The benchmark includes the
case without a sampling matrix.

## 7a. Issue Ledger

Added five scoped cases for fitting, known sampling covariance,
named covariance, fixed-effect covariance and prediction.
The ledger has 1001 cases on 193 of 284 keys. Both deletion controls
passed.

## 8. Consistency Audit

Checked fixed-effect covariance and part-specific output. The
unique part returns a named vector, the shared part a covariance
matrix, and the total adds correlation. Both rendered formula
layouts use the observed covariance order from their own data.
The optimizer succeeds on the checked fit, and the fit verdict
still reports a boundary.

## 9. What Did Not Go Smoothly

The native optimizer's negative log-likelihood was higher by
0.453 on the reference. The matched bounded optimizer reaches
the same active variance bounds as R. The first prediction test
also applied a whole-vector norm to a per-row tolerance. The
final test checks the largest absolute row error directly.
The rendered guide linked its CSV before the build copied the file.
The existing asset-copy step now installs it, and the audit verifies
its bytes against the source data.

## 10. Known Residuals

This slice covers rank one for both kernels. The mixed-rank
pilot reproduces the pinned likelihood, but its public Julia
entry point remains open. Explicit unit weights and the paired
missing-response admission remain to verify through that entry
point. Pinned R also warns when reading the likelihood from a
boundary fit. The Julia result records that status on the fit.
The full package suite and wider parity goal remain open.

## 11. Team Learning

When variance components reach zero, check optimization on the
natural scale before attributing a gap to the likelihood. Report
solver success and boundary status independently.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: both layouts, raw kernels, reversed provider labels,
optional known covariance, active bounds and fixed prediction.

## 12. Cross-Product Coverage

The checked exact intercept-only Gaussian pair has rank one
and unique variances in each named component.

Does NOT cover higher ranks, other families, crossed groupings,
fresh conditional prediction or full numerical warning parity.
