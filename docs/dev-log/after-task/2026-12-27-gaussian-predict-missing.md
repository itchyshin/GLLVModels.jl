# Predict missing responses from fitted Gaussian formulas

## 1. Goal

Expose the checked missing Gaussian response predictions and their standard
errors through ordinary Julia `predict_missing(fit)`. Match R's original
row keys in both input layouts.

## 2. Implemented

A wide Gaussian fit supplies the original table row and its stacked model
row. A retained long Gaussian fit restores its original input order, even
when the rows arrived shuffled. Both return only missing response cells.
In the rank-zero ML fit, the fitted design and coefficient covariance give
the mean standard error. Adding the observation variance gives the
prediction standard error. The existing explicit matrix call remains
available.

## 3a. Decisions and Rejected Alternatives

The ordinary wide table uses the Julia terminology `response`.
`format = :r_table` requests the pinned R label `trait`. Long reports
use the fitted response and unit selectors. The existing Julia Gaussian
default supplies the cells it already kept in its fitted grid. Explicit
include and drop control the missing-cell report. Both policies use the
same measured likelihood in the verified fixed-effect cases. This slice
does not require Julia to remove the masked cells from its stored matrix.

## 4. Files Touched

The new report uses `src/r_api.jl` and saved long input metadata in
`src/formula.jl`. The explicit matrix help in `src/postfit_tables.jl`
points to the relevant retained-fit method. The paired guide,
post-fit reference and README show the workflow. Paired fixtures are
in `tools/r_oracle/gaussian_predict_missing.R` and `.jl`.

## 5. Checks Run

Eighty paired assertions passed. The pinned and naming-candidate R
fixtures matched byte for byte. They also agree with a direct Gaussian
least-squares calculation for the estimates and both uncertainty
columns. The exact wide and long guide blocks ran in clean sessions
in both languages. Julia ran without R on PATH. The 15 legacy
missing-response checks, 10 retained-report regressions and 794 native
post-fit checks passed.

The local Julia site rendered 39 pages and verified 25 navigation targets.
The rendered guide and prediction reference include the new report. The local
R naming-candidate audit verified the source and 369 rendered pages.

R oracle `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The four missing cells include two from the same entirely unmeasured
unit. They give repeated source row 23 in wide data, and distinct
stacked positions 45 and 46. The paired long test switches the input
order and adds a shared slope, exercising row keys and unequal
standard errors. Both response policies still fit 44 measured values.

## 7a. Issue Ledger

The missing-response report and policy gave two scoped cases.
The pinned inventory has 932 cases across 178 of 284 keys.
Both deletion controls passed.

## 8. Consistency Audit

The existing Julia fit and report defaults retain their behavior.
The prior matrix-form prediction and conditional predictor helpers
passed the neighboring regression. The edits are local to the parity
lane. The full core and package suites remain open.

## 9. What Did Not Go Smoothly

The default R slope fit stopped about 3.6e-6 from one checked mean
prediction. Tighter nlminb runs recovered the numeric values but
flagged convergence. The final R fixture uses explicit BFGS with
a tighter tolerance and asserts convergence. The original prediction
tolerance stayed in place.

## 10. Known Residuals

Latent-factor uncertainty and Poisson missing-response reports still
need paired Julia evidence. Joint, joint with loadings, simulation and
bootstrap uncertainty also remain open.

## 11. Team Learning

Compare the row keys and the mean and prediction variances separately.
A repeated source row is valid for a wide report when it indexes
different missing responses. An independent least-squares calculation
isolates optimizer precision from the report formula.

Memory receipt: D-392 and the ordinary Julia workflow decision.
Golden Set: missing responses across three units, including one
entirely unmeasured unit, with both policies and both input layouts.

## 12. Cross-Product Coverage

The evidence covers ordinary rank-zero Gaussian ML missing response
points and quad standard errors with wide intercepts and a shuffled
long shared slope.

`does NOT cover`

Other families, rank-positive standard errors, REML or imputation
of a missing predictor.
