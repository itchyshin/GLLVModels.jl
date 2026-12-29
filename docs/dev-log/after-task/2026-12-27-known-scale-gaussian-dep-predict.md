# Prediction for the known-SD Gaussian unit covariance

## 1. Goal

Match the pinned R training and fresh prediction behavior on the
complete known-SD Gaussian `dep()` fit in wide and long data.

## 2. Implemented

Ordinary Julia `predict` and `fitted` report conditional training
means. Fixed-only calls report the response intercepts. The native
training return is a matrix. Explicit R views retain the input row
order or return the corresponding fitted vector. Training prediction
SEs measure uncertainty in the fixed mean.

Stacked new data use the fitted grouping and response names. An
unseen or missing unit uses its population mean. A missing response
label gives a missing estimate. Fixed-only prediction can omit
the unit column.

## 3a. Decisions and Rejected Alternatives

The conditional prediction applies the Gaussian shrinkage operator
through the fitted spectral factors. This avoids inverting a
rounded covariance. The mean SE comes from the marginal covariance
divided by the unit count. Pinned R uses that SE even when the
point estimate includes a fitted unit effect.

## 4. Files Touched

`src/r_api_dependent_gaussian.jl` implements predictions and fitted
values. The shared long parser retains the row permutation for this
model. `tools/r_oracle/known_scale_gaussian_dep_predict.R` and its
Julia companion check the two R builds. The parity guide and the
known-SD Gaussian decision note record the output and estimands.

## 5. Checks Run

All 303 focused checks, 305 known-SD fit regressions and 1,241
independent Gaussian regressions passed. Each R build replayed
its eight existing tables and supplied eleven admission and label controls.

Both clean guide runs matched 514 ordered rows. The largest
point gap was 1.09e-06 and the largest SE gap was 5.63e-08.

The local audit verified both prediction examples, their data
download, all 39 Julia pages and 25 navigation targets. The
existing R naming candidate passed its 369-page audit.

R source pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The wide test varies response within unit. The long test reverses
the source rows. Fresh data mix seen and unseen units. A Boolean
unit checks that it cannot select the mode of integer unit one.
The wide R view also sees both label columns with conflicting
values. The R view follows `trait`, and the native view follows
`response`.

## 7a. Issue Ledger

The work adds two scoped cases for `predict` and `fitted`. The
ledger has 972 scoped cases on 185 of 284 pinned keys. Both
inventory deletion controls passed.

## 8. Consistency Audit

The earlier Gaussian fits still pass their paired tests. The
naming candidate exposes `response` for long prediction reports
and preserves `trait` for wide reports. Both Julia and R replace
an incoming estimate in a fresh R-style table.

## 9. What Did Not Go Smoothly

The first fixture missed optional grouping, missing labels,
and the distinction between Boolean and integer labels. The
review exposed those paths. The repaired checks cover the pinned
R cases directly, including the column selection when both wide
labels are present.

## 10. Known Residuals

This scope covers the complete, known-SD fit. Fresh SEs are refused
by both engines. The checked training SE concerns the fixed mean.
Full random-effect uncertainty, profile intervals, diagnostic
tables and the omitted-scale fit remain open. The full acceptance
ledger and Julia suites remain open.

## 11. Team Learning

Compare the point estimand and its reported uncertainty separately.
Conditional points on this route still use fixed-mean SEs. Keep
source row order separate from matrix storage order.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: both layouts, fitted and new rows, fixed and conditional
means, missing and unseen labels and the training SE.

## 12. Cross-Product Coverage

The paired prediction evidence covers complete Gaussian wide and
long fits, response intercepts, an independent unit for each
response vector, and an explicit known observation SD.

Does NOT cover missing training measurements, weighted or repeated
observations, the omitted-scale model or uncertainty in fitted modes.
