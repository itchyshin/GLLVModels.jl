# Wide and long binary fits in the reader guide

## 1. Goal

Show ordinary wide and long binary fits in the same section of
“Working with a fitted model,” using one data set and two latent axes.

## 2. Implemented

The wide formula names the six response columns. The long formula uses
the response and unit columns with an explicit rank of two. Both fit a
separate intercept per response. The guide shows how to pass the source
response matrix to the fitted-score and diagnostic methods.

## 3a. Decisions and Rejected Alternatives

The old example thresholded a continuous latent response. On that small
data set the rank-two Laplace fit reported saturation and runaway
loadings. The new fixture simulates Bernoulli observations from moderate
logistic predictors. The scientific model in the example still has one
trial per cell and two latent axes.

## 4. Files Touched

Updated the binary section and its communality reference in
`docs/src/working-with-a-fit.md`. The scope and checks are in DOC97
and in the check log. The exact excerpt and run are saved under
`../gllvm-runtime/working-binary-layouts-1230/`.

## 5. Checks Run

All 13 Julia checks passed. The checked data have 400 units and 2,400 observed binary values. Both
ordinary fits and the direct matrix fit converge at log likelihood
−1618.5335420593026. All fitted probabilities agree exactly. The standalone
render preserves both code blocks, the section anchor and the following
communality reference. The reader landing and the 27 source files pass.

## 6. Tests of the Tests

The Julia verifier executes the actual two guide blocks and compares
the results with the matrix API on the same data. It tests the scores,
randomized residuals with the same seed and a downstream communality
call. The renderer check reads code back from HTML and compares it with
the Markdown source.

## 7a. Issue Ledger

DOC97 gains a Julia reader section with executed companion formulas.
Nine assigned API keys still have open ownership dispositions.

## 8. Consistency Audit

The binary section uses canonical response and unit labels. The following
communality paragraph refers to the actual fit shown in that section.
The other branches touching this page have the same original binary
section. Their Gaussian and model-comparison text was preserved.

## 9. What Did Not Go Smoothly

The quoted long formula probe refused the binary syntax. The supported
ordinary long call takes `@formula(value ~ 1)` with `K = 2`, so the
example uses that route. The quoted wide fit does not accept a passed
loading ridge on this route, so the guide uses the checked unpenalized
fixture.

## 10. Known Residuals

The broader layout audit and both final site renders remain open.
The focused render is a standalone copy of the reader section.

## 11. Team Learning

Run the reader’s actual formula and fitted-score calls on the same
fixture before presenting two layouts as interchangeable. A thresholded
Gaussian fixture can yield an unstable binary fit even when the syntax
is valid.

## 12. Cross-Product Coverage

This check covers ordinary Julia wide and long binary fits, the matrix
comparison and the shown diagnostics. It does NOT cover grouped trial
counts, variational estimation, the R JuliaCall engine or R article
changes.
