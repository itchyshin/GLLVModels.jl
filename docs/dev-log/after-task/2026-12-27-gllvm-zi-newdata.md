# Predict new rows from zero-inflated wide fits

## 1. Goal

Match pinned R predictions on new rows for complete quoted wide
Poisson, NB2, and grouped binomial zero-inflated fits.

## 2. Implemented

Ordinary Julia `predict(fit; newdata, rule=:gllvmtmb)` reads the input
unit and response labels in row order. It uses fitted modes for seen
units and fixed effects for unseen units. It refuses unseen responses.
The default new-data table uses `response`. The R layout uses
`trait`, and the vector layout returns estimates in the same order.

## 3a. Decisions and Rejected Alternatives

The wide fitter retains a copy of the training measurements and labels.
A later change to the input table cannot alter the fitted modes used
for prediction. The original unit column name is part of the fit record.
The public `ZiFit` type and its existing positional constructors remain
available. The existing matrix fit has no fitted labels and refuses this
new-data call.

## 4. Files Touched

`src/families/zi_twin.jl` holds the optional training record.
`src/r_api.jl` attaches it on quoted wide fits and implements new-data
prediction. The paired tests extend `tools/r_oracle/zi_prediction.R`
and `.jl`. The README, reference and parity guide link to the new paired
example.

## 5. Checks Run

The clean R pin and R naming candidate produced 11 identical reference
tables. The 163 focused assertions include 63 new checks on fresh
rows. The three Julia fits match R on reordered and repeated keys,
an unseen unit, link and response scales, and fixed-only predictions.

All 158 existing formula and link checks and 183 native fitter and
post-fit checks passed.

The exact paired tutorial blocks ran and rendered locally. Three keyed
probabilities match within 6.4e-7. The fixed-effects-only predictions
match within 5.6e-7. The Julia process had neither R nor Rscript on its
search path.

The local Julia site verified 47 source hashes, 39 HTML pages and 25
navigation targets. The new guide, both links and existing R family and
prediction references passed.

The R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

Within each Julia fit the seen-unit predictions equal the training values.
The unseen-unit prediction equals the fixed-only value on precisely that
row. The R and Julia comparison uses independently fitted estimates.
A duplicate row and a reordered row make the expected output order
observable.

## 7a. Issue Ledger

Five new cases bring the ledger to 788 scoped cases across 132 of 284
keys. Another 152 have no scoped case. The inventory check and both
deletion controls passed.

## 8. Consistency Audit

The Julia example uses `responses(...)` to fit and `response` to name
the requested output rows. The R wide example uses its fitted internal
column `trait`. Both examples use `unit` as the grouping column.
The training R scale still distinguishes binomial probability per
trial from Julia's native expected successes.

## 9. What Did Not Go Smoothly

The first follow-up residual probe tried to read a unit column.
Pinned R returns a training row number for diagnostics. Joining by
that index confirmed the order and the observed response after the
long table was shuffled.

## 10. Known Residuals

The new-data tests cover intercept-only count and structural-zero
components on rank-one wide models. They do not establish uncertainty
or predictions for other model designs. A separate R residual probe
confirmed all 360 shuffled rows and found that a zero-trial wide cell
is absent and consumes no random draw. Julia residual parity remains
open. The current R naming candidate still requires `trait` in
newdata after a `responses(...)` wide fit. All three families rejected
an otherwise identical table using only the preferred `response` name.

## 11. Team Learning

Check the row keys independently of the fitted values. Prediction
tables and diagnostic tables may identify the same fitted row with
different columns.

Memory receipt: D-392 and the zero-inflated new-data prediction evidence.
Golden Set: two label columns, repeated requests, seen-unit exact match,
unseen-unit fixed fallback, and unseen response refusal.

## 12. Cross-Product Coverage

Fresh rows for complete quoted wide Poisson, NB2, and grouped binomial
zero-inflated fits, with one unit latent axis and no covariates.

`does NOT cover`

Prediction uncertainty, other model designs, or Julia randomized
quantile residuals.
