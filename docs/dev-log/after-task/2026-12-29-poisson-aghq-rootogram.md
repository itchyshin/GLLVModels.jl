# Poisson quadrature rootograms

## 1. Goal

Verify the conditional and marginal rootograms for complete and
masked rank-one Poisson fits using 15-node quadrature.

## 2. Implemented

The paired oracle checks both simulation choices, the attached bin
table, the count tail, and the drawn marks. The reader reference
describes how masked counts and new unit scores enter the check.

## 3a. Decisions and Rejected Alternatives

The R and Julia draws use their own seeds. Compare the observed bins
directly, and use independent fitted count probabilities to check the
simulation mean in each engine.

## 4. Files Touched

The paired checks extend `tools/r_oracle/poisson_aghq_diagnostics.R`
and `tools/r_oracle/poisson_aghq_diagnostics.jl`. The note is in
`docs/src/diagnostics.md`.

## 5. Checks Run

Both R builds produced 14 byte-identical result files. The Julia
replay passed 82 assertions and rendered four rootograms. For
the selected response, the plots use 55 complete or 53 measured
counts and 1,000 draws each.

## 6. Tests of the Tests

The conditional check uses Poisson probabilities at the fitted rates.
The marginal check integrates over a new standard-normal score. The
checks use the resulting bin variances to account for Monte Carlo error.

## 7a. Issue Ledger

This adds a case for the predictive check key. The assigned quadrature
profile remains open.

## 8. Consistency Audit

Both plot types retain the measured counts of the selected response.
The tail pools counts above four. Conditional and marginal expected
bin totals equal the observed sample size.

## 9. What Did Not Go Smoothly

A proposed check compared the sum of simulated mean bin frequencies
as an exact floating-point equality. The final check allows rounding
error while keeping the measured count exact.

## 10. Known Residuals

The final integrated package and site checks are pending.

## 11. Team Learning

A rootogram can agree on every observed bin and still use the wrong
simulation distribution. Check the two components independently.

## 12. Cross-Product Coverage

This covers complete and masked rank-one Poisson quadrature rootograms.
It does NOT cover other families, nested quadrature, or other plot types.
