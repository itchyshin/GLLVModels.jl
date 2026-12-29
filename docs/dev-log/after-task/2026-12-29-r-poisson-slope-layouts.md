# R Poisson phylogenetic slopes in two layouts

## 1. Goal

Add a wide formula to the worked Poisson random-slope example using the
same measured counts and predictor values.

## 2. Implemented

The long example names the response column explicitly. The new wide
example keeps one count per input row and drops the unmeasured response
cells. Both formulas keep the same species grouping and tree.

## 3a. Decisions and Rejected Alternatives

A conventional pivot would put counts with different predictor values on
one row. Keeping one count per row preserves the existing simulated data
and the model. The section points to the shared-predictor Gaussian
example for the more compact layout.

## 4. Files Touched

The reader example is in the R article
`vignettes/articles/random-slopes-nongaussian.Rmd`. DOC97 and the Julia
check log record the paired evidence.

## 5. Checks Run

Pinned R and the naming build each fitted both layouts. All 300 keyed
measurements, predictor values and fitted link values matched in each
comparison. Likelihood, coefficients and the labelled six-by-six
covariance matched exactly. Both layouts converged with positive-definite
reported information. The local article render shows both exact calls and
both 300-count summaries.

## 6. Tests of the Tests

The verifier checks the 600 empty cells separately from the 300 measured
counts. It keys predictions by species, response and predictor before
comparing values. It checks the fitted covariance labels and independently
compares the squared reported SDs with its diagonal.

## 7a. Issue Ledger

Adds documentation evidence to DOC97. The Julia API inventory is unchanged.

## 8. Consistency Audit

The guide uses the canonical response selector and wide formula helper.
The slope SD table now carries the intercept and slope labels for each
response. The separate heavy structured examples retain their documented scope.

## 9. What Did Not Go Smoothly

The first probe used the legacy global tree option and printed a
deprecation notice. The checked guide supplies the tree in each slope term.

## 10. Known Residuals

The layout audit and final integrated acceptance checks remain open.

## 11. Team Learning

For equivalence under a change in layout, preserve predictor values in
addition to response counts. A pivot can otherwise change the model while
leaving the number of outcomes unchanged.

## 12. Cross-Product Coverage

This slice checks native R at the pinned source and the local naming
candidate. It does NOT cover Julia random-slope estimation, uncertainty
coverage, or the article's larger spatial and correlated-slope examples.
