# Zero-inflated training prediction

## 1. Goal

Match training predictions from pinned R for Poisson, NB2 and grouped
binomial zero-inflated fits. Keep the ordinary Julia defaults.

## 2. Implemented

Ordinary Julia predict and fitted accept `rule=:gllvmtmb`.
The rule selects the R prediction scale. The table, matrix and vector
options select the output layout. Wide tables vary response within
unit. A supplied row permutation restores long input order.
`re_form=:zero` requests fixed effects only.

## 3a. Decisions and Rejected Alternatives

The grouped-binomial R response is the probability of success per
trial after accounting for structural zeros. The native Julia response
is the expected number of successes. The R rule computes probability
directly and keeps known zero-trial cells in matrices. Its table and
vector omit those cells, as pinned R does.

## 4. Files Touched

The prediction methods are in `src/postfit.jl` and `src/r_api.jl`.
The paired tests are `tools/r_oracle/zi_prediction.R` and `.jl`.
The README, API, response-family guide and parity guide show the
ordinary calls and link to the paired example.

## 5. Checks Run

The clean pin and the R naming candidate produced eight identical
reference tables. The 100 focused Julia checks exercised 1,320 wide
and 360 shuffled long prediction rows. All 341 regression checks
passed, including the existing Laplace and grouped-binomial tests.

Both tutorial blocks ran and rendered in clean local sessions.
The 360 keyed grouped-binomial probabilities agreed within 8e-7.
Fixed-only predictions agreed within 6e-7. The Julia run had neither
R nor Rscript on its search path.

The local Julia build verified 47 source hashes, 39 HTML pages and 25
navigation targets. The new guide, both links and existing R prediction
and family references passed.

The R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The tests evaluate both engines at the same fitted R parameters.
Independent fits are compared separately using a tolerance that
allows for the measured differences between optima. The tutorial
checks that native expected successes equal probability times
trials. Mixed trial counts detect a scale mix-up, and the shuffled
rows detect a table order mix-up.

## 7a. Issue Ledger

Six new cases bring the inventory to 783 scoped checks across 132 of
284 keys. The export and S3 deletion controls passed. Another 152 keys
have no scoped case.

## 8. Consistency Audit

The tutorial uses `responses(...)` and `unit` for the wide fit.
The companion checks verify that the legacy R column `trait` and the
new `response` label select the same measurements. R uses unit first
in the actual prediction table.

## 9. What Did Not Go Smoothly

The first schema probe assumed the table followed formula order.
Pinned R put unit first. The tests now check the names and order
against the table that predict actually returns.

## 10. Known Residuals

R follow-up probes matched training predictions on the same data
passed as newdata. All three fits reproduced seen units, assigned
population predictions to an unseen unit, and refused an unseen
response. R selected responses before drawing seeded quantile
residuals. The ordinary Julia methods still need these checks.

## 11. Team Learning

Check the scale, conditioning and output order of each prediction
independently. A grouped-binomial response needs trials to convert
probability into expected successes.

Memory receipt: D-392 and the zero-inflated training prediction evidence.
Golden Set: known zero trials, shuffled long rows, per-trial probability,
and fixed-only predictions.

## 12. Cross-Product Coverage

Poisson, NB2 and grouped binomial zero-inflated training predictions
on the checked rank-one models.

`does NOT cover`

Julia new-data predictions, quantile residuals, or prediction intervals.
