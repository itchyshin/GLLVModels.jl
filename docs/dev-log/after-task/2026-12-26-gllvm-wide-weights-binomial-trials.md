# Wide Poisson weights and grouped-binomial trials

## 1. Goal

Match weighted wide Poisson fitting through ordinary Julia `gllvm`.
Verify the existing Julia long route for grouped binomial trials
against the three R input forms.

## 2. Implemented

Quoted wide Poisson fits accept one weight per row of the input table.
The package passes non-unit weights to the existing Poisson
fitter. Supplying all ones produces the same fit and likelihood
criteria as omitting weights on this wide route. The reference and
paired guide explain the weight order, count convention and likelihood
reporting.

## 3a. Decisions and Rejected Alternatives

The vector follows table-row order, which allows weights to be matched
to unit labels even when the table is reversed. Julia uses its existing
matrix convention for Poisson post-fit methods. The older matrix
fitter keeps its handling of explicit weights. In the grouped-binomial
comparison, the long Julia measurement column records successes and
`N` stores trial counts by response and unit.

## 4. Files Touched

The wide option is in `src/r_api.jl`. The README, Julia API reference
and parity guide show it. The paired R and Julia tests are in
`tools/r_oracle/poisson_weights.*` and `tools/r_oracle/binomial_trials.*`.
The case ledger and the wide Poisson and Bernoulli acceptance leaves
record the results.

## 5. Checks Run

The pinned R library is gllvmTMB 0.9.3 from
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. The local R response-naming
candidate was also tested. The weighted Poisson comparison passed 42
Julia assertions, including 12 for units with zero weights. The
grouped-binomial comparison passed 20. Existing Poisson weight and
wide Gaussian tests passed 88 assertions. The unweighted Poisson
exposure regression passed 15. Both inventory deletion controls
passed. Both Gaussian tutorials ran and rendered. The strict local
Julia site rendered 39 pages and passed the reader audit. The full
package test suite remains pending.

## 6. Tests of the Tests

The weighted table was reversed, including its weight vector. This
catches code that sorts unit labels without moving the weights. Both
engines check refusal of wrong-length vectors and matrices. Unit
weights check that an explicit argument leaves ordinary likelihood
criteria available on the new wide route. Grouped binomial sizes vary
from 3 to 10, so replacing them by Bernoulli trials cannot pass the
likelihood or CDF comparison.

## 7a. Issue Ledger

The full parity goal remains active. The ledger records 146 scoped
cases touching 29 of 284 pinned keys. The quoted wide Julia
success/failure syntax is still open. D-394 and the closing-run PR
boundaries apply.

## 8. Consistency Audit

At positive-weight units, the largest pinned R to Julia conditional
prediction difference was 2.16e-5 on the log scale and 1.99e-4 counts.
Both engines count 400 measured cells, including all 100 cells at
zero-weight units. Conditional predictions and quantile residual bounds
agree on the full grid. For grouped binomial, the likelihood gap was
1.47e-9 and the probability gap was at most 1.14e-6.
The observation count was 300 groups.

## 9. What Did Not Go Smoothly

The first wide implementation forwarded all-ones vectors to the
matrix fitter, which treats every explicit vector as weighted for
likelihood reporting. The new wide call normalizes an all-ones vector
after checking its length, and a regression preserves the old matrix
behavior.

## 10. Known Residuals

Wide Julia grouped-binomial pairs, weighted Poisson models with
covariates and weighted Wald covariance require separate checks.
The positive-weight result covers fitted units on a complete grid.

## 11. Team Learning

Test both omitted and explicit unit weights on a newly added fit call.
For count comparisons, labels and weight order need a deliberate
permutation to exercise alignment.

Memory receipt: D-392 governs R-equivalent arguments, native defaults,
and compatibility. Golden Set: reversed unit order, weight dimensions,
explicit unit weights, differing trial sizes and measured-cell counts.

## 12. Cross-Product Coverage

Positive-weight Poisson covers wide and long entry points, training
prediction and ordinary likelihood criteria. The zero-weight experiment
covers the complete wide grid, training prediction and residual bounds. Grouped binomial covers the
long Julia fit against the three checked R forms, conditional
predictions and quantile residual bounds.

`does NOT cover`

Wide Julia grouped-binomial pairs, weighted covariate fits, and
weighted Wald covariance remain open.
