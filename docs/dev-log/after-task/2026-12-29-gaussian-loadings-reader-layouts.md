# Gaussian covariance and loading reports with both data layouts

## 1. Goal

Show how to read total covariance, rotate loadings and compare
loading constraints on the same data stored in either layout.

## 2. Implemented

The covariance example now fits both layouts directly in both
packages. The loading examples use direct long formulas in R
and a keyed reshape followed by the named response formula
in Julia.

## 3a. Decisions and Rejected Alternatives

Julia's long Gaussian fit can report covariance when supplied
with the fitted response labels. The named rotation report needs
the response matrix and the fitted design. The Julia example
creates those through its regular wide fitting call, using the
unit and response keys to place each value.

## 4. Files Touched

The examples are in `docs/src/gllvmtmb-parity.md`. The exact
snippets, logs and standalone preview are in
`../gllvm-runtime/gaussian-loadings-reader-layouts-1230/`.

## 5. Checks Run

The two R builds agree on the comparisons. Within a build, the
rank-one covariance matrices agree across layouts to 5.59e-9,
the rank-two standardized loadings agree to 2.49e-11 and the
Wald rule pins the same three entries. All 11 Julia checks
passed. Named covariance agreed across layouts to 1.78e-15.
The checks also cover the correlation, rotated loadings, score
labels and the Wald constraint. The reader-surface check and
the three preview anchors passed.

## 6. Tests of the Tests

The covariance check asserts the two different Julia response
orders before comparing numerical entries. The constraint check
compares the full matrix, including free entries. The R rotation
check compares the response and axis keys before the coefficients.

## 7a. Issue Ledger

This adds evidence to DOC97. Nine assigned API keys remain open.

## 8. Consistency Audit

The loading plot already links to the rotation fit. The constraint
example now links to the same reshaping and keeps R standard errors
enabled for Wald retention.

## 9. What Did Not Go Smoothly

The Julia long fit accepted the covariance request. On the same
object, the named rotation did not have a method and the Wald
suggestion needed the original response matrix. The guide uses the
named response formula for those reports after reshaping.

## 10. Known Residuals

The final integrated Documenter and pkgdown checks remain pending.

## 11. Team Learning

Compare response-axis labels before matrix entries. Matching dimensions
alone do not reveal a different response order.

## 12. Cross-Product Coverage

This checks the complete Gaussian unit-tier examples. It does NOT cover
missing cells, repeated response-by-unit rows or structured loadings.
