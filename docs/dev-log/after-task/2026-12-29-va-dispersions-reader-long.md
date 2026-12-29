# Gamma and NB2 variational fits in both data layouts

## 1. Goal

Show how to fit Gamma and NB2 variational models from long data
while preserving response-specific dispersion.

## 2. Implemented

The guide now gives the native R long formula for each model.
In Julia the examples reshape by unit and response before calling
the corresponding wide variational formula.

## 3a. Decisions and Rejected Alternatives

Use the original seven-response rank-two fixtures. Directly fitting
long data in R preserves the separate response terms. Julia uses
the same fit options after reshaping. Keep explicitly missing
values and measured NB2 zeros distinct.

## 4. Files Touched

The examples are in `docs/src/gllvmtmb-parity.md`. Executed snippets,
fit tables, logs and standalone renders are in
`../gllvm-runtime/va-dispersions-reader-long-1230/`.

## 5. Checks Run

The two Gamma layouts use the same 1,181 measurements across 1,190
retained positions. Both NB2 layouts preserve 1,391 measurements
across 1,400 positions, including 161 observed zeros. The largest
difference in the R variational bound across layouts is 1.52e-9.
All 26 Julia assertions passed.

## 6. Tests of the Tests

Reverse the input rows before reshaping in Julia. Recover the
measured mask from the actual fitted unit and response indices in
R. Check the seven natural dispersion estimates separately from
the objective and loading covariance.

## 7a. Issue Ledger

This advances DOC97. The nine assigned API keys remain with their
owners.

## 8. Consistency Audit

The Julia fits produce identical results after reshaping.
Each R build reproduces the checked layout comparisons. Both
standalone renders include the original wide and new long examples.

## 9. What Did Not Go Smoothly

The checked NB2 estimates differed by up to 5.38e-4 on the natural
size scale across R layouts, slightly beyond the initial absolute
bound. Both R guide fits use the same explicit optimizer tolerances. The
maximum gap fell to 6.61e-5 on the natural size scale and 8.20e-6
on the fitted log scale. The original absolute bound passed after
this change.

## 10. Known Residuals

The final Documenter and pkgdown checks remain pending. These
examples require a complete grid of keys with explicit missing
values allowed.

## 11. Team Learning

Check each dispersion in formula order. Agreement in the fitted
bound alone cannot detect a response-order mistake or substitution
of a shared dispersion.

## 12. Cross-Product Coverage

This covers the masked rank-two Gamma and NB2 variational fits.
It does NOT cover direct long Julia variational formulas, other
families or the final integrated website builds.
