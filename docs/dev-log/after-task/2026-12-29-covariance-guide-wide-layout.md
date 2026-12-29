# Wide and long Gaussian covariance guide

## 1. Goal

Run both data layouts in the R covariance and correlation guide for
the rank-two Gaussian model with the diagonal Psi component switched off.

## 2. Implemented

The worked example uses `response` in long data and `responses(...)`
in wide data. It fits each model in both layouts and prints the paired
likelihoods using the original example data and fit controls.

## 3a. Decisions and Rejected Alternatives

The example uses the existing 180 individuals and five measured
responses, with standard errors disabled as before. The wide formula
for the loadings-only model now runs beside the default-Psi model.
The repeated-measures formulas remain labelled as illustrations.

## 4. Files Touched

The R response-naming candidate updates
`vignettes/articles/covariance-correlation.Rmd`. The Julia parity
lane records the verified example in DOC97 and the check log.

## 5. Checks Run

Both layouts use the same 900 keyed measurements for each model. The
maximized likelihoods, 900 fitted predictions per model, and labelled
total and shared covariance matrices match exactly across layouts.
The pinned R build returns the same likelihoods with its existing
formula spellings. The local pkgdown build passed. Its source check
matched 382 staged and live inputs, preserved all 369 HTML paths, and
verified both links to the article and four byte-identical figures.

## 6. Tests of the Tests

The exact R source chunks provide the fits. The independent check
sorts by individual and response, rejects duplicate keys, and compares
observed values before comparing fitted values. It independently
checks the covariance labels and verifies the advisory for the model
without Psi.

## 7a. Issue Ledger

DOC97 gains the worked covariance guide. The scope remains the stated
Gaussian examples. The API inventory key count is unchanged.

## 8. Consistency Audit

Rose verified the paired example against the fitted and rendered
results. The covariance article is the sole changed HTML page. The
communality section's legacy interpretation is being corrected on the
owner branch carrying `fbef39b3`.

## 9. What Did Not Go Smoothly

The stored long table names the response column `trait`. The tutorial
renames that column on its local copy so the displayed formula and
selector use the same preferred name.

## 10. Known Residuals

The site-wide DOC97 audit and final integrated builds remain open.

## 11. Team Learning

A wide formula sketch can look complete in the rendered page even
when the article never fits it. Check the executable chunk and its
fitted row keys before recording a layout as covered.

## 12. Cross-Product Coverage

Both R package builds verify the complete-data Gaussian example. The
scope label `does NOT cover` applies to Julia fits, repeated-measures
model equivalence, and uncertainty intervals.
