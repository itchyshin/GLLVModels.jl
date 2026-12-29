# Exact Gaussian paired kernels with different ranks

## 1. Goal

Fit the same two Gaussian kernels through ordinary Julia `gllvm`
and pinned R `gllvmTMB`, with different latent ranks and an
observation standard deviation fixed at zero.

## 2. Implemented

Both layouts accept separate ranks and one optional weight per
input row. Each retained measurement needs weight one. A dropped
long response leaves its weight position in the input vector and
removes its row and column from the supplied covariance. The
predictor and extractors keep their original observed row order.

## 3a. Decisions and Rejected Alternatives

Optimize in a common internal unit and response order so rounding
and input layout do not steer the mixed-rank example to different
optima. Preserve the order of the fitted data and its predictions.
Retain the existing bound of zero on each unique variance. For a
higher-rank fit, also try nonzero starting entries below the loading
diagonal. Prefer valid, converged results and compare their objective
values. Check the likelihood before snapping a variance to zero.

## 4. Files Touched

The ordinary Julia formula route and its Gaussian fit, paired R and
Julia fits, native regression, verified-cases ledger, rendered
parity guide, API and structured-dependence pages.

## 5. Checks Run

622 paired, 15 native, 262 neighboring and 29 clean tutorial
assertions passed. The largest mixed-rank coefficient
and named covariance gaps were 3.55e-6 and 1.23e-5. The pinned and
candidate R tables reproduced byte for byte after checking the
public uncertainty report. The runtime pin check matched 297 source
files and the installed shared library.

The fresh Julia build checked 39 pages, 25 navigation targets,
two reference links and the downloadable CSV. The existing
369-page R naming candidate passed its site audit. The scope
review cleared this local checkpoint. Package-wide tests remain
part of the wider goal.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The mixed-rank fit estimates 17 parameters. The two layouts have
the same likelihood, and five of six unique variances reach zero
on this fixture. The dropped-row test checks all retained
prediction keys. Incorrect weight lengths, a wide weight matrix,
nonunit retained weights, and a full-size sampling covariance
under the drop policy are refused. A nonfinite weight on a dropped
row is ignored; the same value on a measured row is refused. The downloadable tutorial
repeats the fit at the precision readers actually receive.

## 7a. Issue Ledger

Three new cases cover the mixed-rank formula, named covariance
components and dropped-row known covariance. The ledger has
1004 cases on 193 of 284 pinned keys. Both deletion controls passed.

## 8. Consistency Audit

Both packages withhold public coefficient uncertainty when the
fitted Hessian is indefinite. The R raw report still has finite
entries. The paired tests distinguish the raw values from the
public summary and covariance.

## 9. What Did Not Go Smoothly

Before ordering the internal likelihood identically, the clean
tutorial's long fit was 0.00548 log-likelihood units below its
wide fit. The paired fixture at stored full precision had
passed. A native fixture then exposed the higher-rank fit
settling at the rank-one optimum on another equivalent input.
A common input order and an additional deterministic start fixed
these cases without altering the source rows or the comparisons. Independent review
found that a failed restart could displace a successful one and
that snapping a variance could invalidate the covariance. The
selection now prefers valid converged results, and the rounding
controls exercise both feasible and singular values. When neither
restart has a finite likelihood, both engines refuse the fit.

## 10. Known Residuals

The pinned include policy accepts the full sampling covariance
and preserves all 72 training prediction positions while fitting
71 measurements. When all three responses are missing for a
unit, prediction still has 72 positions and the measured frame
and matrix each have 69 rows. Julia support for that policy remains open.
Non-default rho was refused by pinned R on the two-kernel formula.
The wider parity inventory and package-wide suite remain open.

## 11. Team Learning

Run downloadable examples exactly as written. Rounded input and
different observation orders can send a bounded optimizer to
different solutions even when the covariance model is identical.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: rank (2, 1), both layouts, named covariance, unit
weights, one dropped measurement and the raw versus public
uncertainty boundary.

## 12. Cross-Product Coverage

Checked exact Gaussian ML with zero observation SD, two named
kernels on one unit column, a unique diagonal for each kernel,
and response intercepts.

Does NOT cover other families, response retention, correlated
random slopes, fresh conditional prediction or uncertainty
outside the checked fixtures.
