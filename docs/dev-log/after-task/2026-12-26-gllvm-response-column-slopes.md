# Gaussian response-column slope helpers

## 1. Goal

Make R's four remaining response-column slope spellings work in
ordinary Julia `gllvm`, with the same fitted Gaussian model and
slope covariance on the checked long-data routes.

## 2. Implemented

Ordinary quoted formulas now accept `slope`, `phylo_slope`,
`animal_slope` and `spatial_slope`. The existing Gaussian
response coefficient likelihood fits these slope-only bases.
`extract_Sigma` exposes the predictor names and response labels
at `level = :column_slope`. The spatial source also reports its range.

## 3a. Decisions and Rejected Alternatives

Put fixed intercepts outside the slope bar. A full bar fits
covariance across the slope predictors and a diagonal bar fits
separate variances. For one predictor the result uses the same
canonical part as R, including with the diagonal bar. The legacy
`phylo_slope` animal-matrix spellings use the corresponding
relationship matrix and keep R's phylogenetic source label.

## 4. Files Touched

The ordinary formula parser recognizes the four public markers and
routes them through the existing coefficient fitter. The paired
checks live in `tools/r_oracle/response_coefficient_slope.R` and
`tools/r_oracle/response_coefficient_slope.jl`. The help, API
reference, paired guide and README show the ordinary workflow.

## 5. Checks Run

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
All 217 focused checks passed across 12 fits. Another 1,768
neighboring checks passed. Both exact tutorials ran in fresh
processes and rendered. Their maximum paired difference was 1.69e-6. The
Julia site verified nine source hashes, 39 pages and 25 navigation
targets. The rendered slope guide and its API link passed. The existing
R pkgdown slope helper pages were checked.

## 6. Tests of the Tests

The check compares the predictor axes, response names and
selected part separately from the covariance number. Predictions
are joined by unit and response. The tests also check long-data
admission, explicit rejection of duplicate predictors and the
required named spatial mesh.

## 7a. Issue Ledger

Seven scoped cases bring the ledger to 351 cases across 85 of 284
pinned entries. The other 199 entries have no scoped case. Deleting
a pinned export or S3 method still fails the inventory check.

## 8. Consistency Audit

Full and diagonal fits pass on IID, phylogenetic, animal and
spatial sources. The tree case and both legacy animal-matrix
spellings match pinned likelihood and predictions. The existing
kernel slope and no-intercept coefficient tests passed again.

## 9. What Did Not Go Smoothly

The first tree fixture reused data generated from a different
relationship covariance. Both engines fit the same likelihood
and predictions, but the slope covariance was large and differed
by up to 8.3e-5 elementwise. The verified tree fixture generates
the slopes using the matching tree. The original covariance
tolerance stays in force.

## 10. Known Residuals

Legacy scalar slopes over a grouping column other than the response
factor need separate coverage. The next display and residual scale
probe recorded R output on fitted native and variational examples
and on transported fields from a fitted Julia bridge model. The
three classes refuse a single residual scale. These findings leave
the Julia display work open.

## 11. Team Learning

The covariance estimand and the reported source label can differ
in what they identify. Compare both. The phylogenetic alias with
`A` or `Ainv` is an example where the fitted animal covariance
and the pinned phylogenetic label are both deliberate.

Memory receipt: D-392. Golden Set: both bars, the single-predictor
part, labelled slope matrices and the fitted spatial range.

## 12. Cross-Product Coverage

Checked long Gaussian IID, phylogenetic, animal and spatial
response-column slopes.

`does NOT cover`

Other grouping factors, other response families, interval coverage
or final package acceptance.
