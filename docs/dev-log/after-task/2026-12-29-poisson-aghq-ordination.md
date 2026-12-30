# Poisson quadrature ordination from the fitted model

## 1. Goal

Report the fitted response loadings and unit modes together and
verify their meaning on ordinary Poisson quadrature fits.

## 2. Implemented

Ordinary Julia `extract_ordination` now supports the saved
Poisson quadrature fit. The report contains scores, loadings and
unit IDs. It supports named or plain matrices and returns copies.

## 3a. Decisions and Rejected Alternatives

The loadings-only model has zero latent means. Its total and
innovation scores coincide, and the mean component is zero.
The observation tier is absent.

## 4. Files Touched

The method is in `src/r_api_extractors.jl`. The paired
`tools/r_oracle/poisson_aghq_scores` scripts now check the ordination
and its implied conditional predictor. The post-fit guide shows the call.

## 5. Checks Run

All 51 Julia checks passed in 18.8 seconds. Both R builds
returned byte-identical score and loading tables. The largest aligned
gaps were 1.99e-6 for scores and 1.57e-6 for loadings. The focused
extractor guide rendered with both language examples.

## 6. Tests of the Tests

The oracle checks scores and loadings at their fitted labels, aligns
a common loading sign, and reconstructs the conditional predictor
from both quantities. A mutation check confirms the result is a copy.

## 7a. Issue Ledger

This extends the verified ordination cases. The assigned quadrature
variance profile remains separate.

## 8. Consistency Audit

The reported score matrix agrees with the saved `getLV` result.
The zero mean component keeps the same response loadings and labels.
The predictor uses total scores together with the fixed intercepts.

## 9. What Did Not Go Smoothly

The existing score accessor exposed the modes on their own. The
paired check now verifies the combined report and the predictor it implies.

## 10. Known Residuals

The final integrated package and site checks still require the frozen
revisions.

## 11. Team Learning

Reconstructing a predictor from scores and loadings checks that the
two matrices use the same scale and orientation.

## 12. Cross-Product Coverage

This covers complete and masked rank-one Poisson quadrature fits.
It does NOT cover rotated ordinations, latent mean predictors or
nested quadrature.
