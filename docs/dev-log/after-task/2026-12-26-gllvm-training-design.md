# Fitted design matrices and residual degrees of freedom

## 1. Goal

Expose a fitted Gaussian design and the residual degrees-of-freedom
count through ordinary Julia methods. Compare the design rows, parameter
counts and likelihood refusals with pinned R.

## 2. Implemented

Julia now exposes the StatsAPI methods `modelmatrix` and
`dof_residual`. The wide Gaussian design returns one numeric row per
measured cell, in fitted observation order. The residual count uses
the fitted observation and parameter counts. It propagates the
ordinary likelihood refusal on a weighted Poisson fit.

## 3a. Decisions and Rejected Alternatives

The accessors use Julia's standard statistics generics. The design
comes from the fitted model and keeps the response order of its
coefficient columns. A native fit that needs a response matrix to
count observations takes that fitted matrix and any mask explicitly.

## 4. Files Touched

The accessors are in `src/r_api.jl`. The README, API reference, parity
guide and both Gaussian tutorials describe them. Paired comparisons
are in `tools/r_oracle/training_design.R` and
`tools/r_oracle/training_design.jl`. The ledger and training-design leaf
record their scope.

## 5. Checks Run

Pinned R gllvmTMB is from
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. The pinned library and
response-naming candidate passed the R checks. The Julia comparison
passed 45 assertions. The long Gaussian contrast comparison passed six
more. Existing wide Gaussian tests passed 75 assertions and the missing
Gaussian regression passed 29. The inventory checker caught both
deliberate row deletions. Both paired tutorials ran and rendered.
The final local Julia site passed the audit of all 39 rendered pages
and the five recorded source hashes.

## 6. Tests of the Tests

The complete design has 180 rows. Removing ten measured Gaussian
cells reduces the fitted design and residual count by ten. The
diagonal model exercises the implicit intercept design, and mutating
a returned matrix leaves later results intact. The binding tests show
that the public names are the StatsAPI generics.

## 7a. Issue Ledger

The full parity goal stays active. The ledger now has 167 scoped
cases spanning 32 of 284 inventory keys. The current design comparison
covers numeric values and order. R's column labels, contrast overrides
and the other fitted classes still need evidence.

## 8. Consistency Audit

Every matrix entry matches R on the complete, masked and diagonal
fixtures. Julia and R report residual degrees of freedom of 173, 163
and 244 for those models. The grouped-binomial count is 294 from
300 measured cells and six fitted parameters. The native unweighted
Poisson fit returns 392 from 400 cells and eight parameters. The
weighted Poisson fit refuses the ordinary residual count. The retained
long Gaussian design has 174 measured cells and five columns. The
matched fit returns 165 residual degrees of freedom.

## 9. What Did Not Go Smoothly

The native counts use different fitted data receipts. Wide Gaussian
fits store the entire response grid, while the grouped-binomial fit
needs its original response matrix. For an ordinary masked Gaussian
fit with a retained training record, the residual method counts the
recorded mask. Legacy variational and likelihood count fits can share
their public type. The new residual accessor checks the fitting record
before accepting a count fit. The paired variational Poisson check
refuses a count in both engines. An older Julia count fit without a
likelihood-fitting record remains ambiguous.

## 10. Known Residuals

Training-frame and term recovery, named design columns, R contrast
overrides and other fit classes remain open. The full package test
suite remains open.

## 11. Team Learning

Check the training row order and the observed mask before comparing
fitted design matrices. Compare residual degrees of freedom with the
likelihood parameter count from the same fit.

Memory receipt: D-392 covers API compatibility. Golden Set: support
for complete, masked and diagonal designs, grouped trials, and a
non-unit-weight likelihood refusal.

## 12. Cross-Product Coverage

The verified designs are complete, masked and diagonal wide Gaussian
fits, and a retained long Gaussian design fitted with sum contrasts.
The residual count checks also cover grouped binomial and ordinary
Poisson likelihood fits, and weighted and variational refusals.

`does NOT cover`

Other fitted designs, user-specified contrast schemes, named matrix
metadata, or all likelihood and variational fit classes remain open.
