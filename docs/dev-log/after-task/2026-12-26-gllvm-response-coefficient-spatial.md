# Gaussian spatial response coefficients

## 1. Goal

Fit labelled spatial response coefficients with ordinary Julia
`gllvm` and verify the fitted covariance and range against pinned R.

## 2. Implemented

The quoted Gaussian formula accepts `spatial_coef`. Ordinary
`make_mesh` accepts `id_col` and retains the row labels in the
mesh. The model estimates the spatial range. Ordinary
`extract_Sigma` reports the response locations, projected
correlation, coefficient covariance and practical range.

## 3a. Decisions and Rejected Alternatives

Use the same triangulation in the paired fits. Normalize the
projected covariance to a unit diagonal before multiplying it
by the coefficient covariance. The sparse precision factorization
uses real-valued matrices. The first derivative includes the
variance normalization, so optimization can estimate the range.

## 4. Files Touched

The spatial projection is in `src/r_api_response_spatial.jl`.
Ordinary coefficient fitting and mesh construction use it with
the existing Gaussian likelihood and SPDE builders. Paired checks
are in `tools/r_oracle/response_coefficient_spatial.R` and
`tools/r_oracle/response_coefficient_spatial.jl`. The conditional
covariance and derivative are recorded in the spatial range decision
note.

## 5. Checks Run

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
All 120 focused and 1,644 neighboring checks passed. Both exact
tutorials ran in fresh sessions and rendered. Their largest paired
difference was 2.20e-7. The Julia site verified eight source
hashes, 39 rendered pages and 25 navigation targets. The rendered
spatial example and its API link passed. The existing R pkgdown
`spatial_coef` and `make_mesh` reference pages were checked.

## 6. Tests of the Tests

The long Julia mesh is supplied in reverse response order.
Its projector agrees with the correspondingly reversed R
projector, and the fitted covariance uses response order. A
central finite difference checks the analytic range derivative
and its zero diagonal. The defaults of unlabelled mesh construction
and the SPDE observation fit passed their existing checks.

## 7a. Issue Ledger

Six cases bring the ledger to 344 cases across 81 of 284 pinned
entries. The remaining 203 entries have no scoped case. Removing
a pinned export or S3 method fails the inventory check.

## 8. Consistency Audit

Five paired fitted examples check likelihood, both covariance
factors, fitted range, coordinates and predictions keyed by
unit and response. The missing-response fit keeps two missing
positions in the output. Its likelihood uses 106 measured rows.

## 9. What Did Not Go Smoothly

The first full-covariance wide reference stopped with an optimizer
warning. Its original pathway means also captured the planted
pattern in spatial slopes. The verified wide example uses a
diagonal coefficient covariance and distinct slopes within each
pathway. Both fitted variance components are positive. Wide
full-covariance coverage remains open.

## 10. Known Residuals

The check uses shared mesh geometry. Default triangulations can
differ between the packages. Inference and other spatial model
classes need their own checks. Six pinned slope-only spellings
matched existing coefficient endpoints in a separate probe.
Another 18 Julia probe checks reproduced their point estimates
through the already tested coefficient formulas.

## 11. Team Learning

The fit must use projected covariance and its derivative on the
same response order. Compare the projector before attributing a
difference to the optimizer. DRM received the shared-geometry and
derivative verification approach.

Memory receipt: D-392. Golden Set: reversed mesh labels, projected
unit diagonal, fitted range, retained missing positions and the
wide diagonal coefficient fit.

## 12. Cross-Product Coverage

Verified long Gaussian full, diagonal and slope-only spatial
coefficient fits, a long missing-response fit, and a wide Gaussian
diagonal fit with response metadata.

`does NOT cover`

Default mesh geometry equivalence, wide full-covariance spatial
inference, slope-only public aliases or final package acceptance.
