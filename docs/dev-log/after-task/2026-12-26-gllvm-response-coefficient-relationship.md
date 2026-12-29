# Dense relatedness for Gaussian response coefficients

## 1. Goal

Fit Gaussian response coefficients with a dense phylogenetic or
animal covariance through ordinary Julia `gllvm`, then compare
the fitted model with pinned R.

## 2. Implemented

Quoted formulas admit dense `vcv` in `phylo_coef` and dense `A`
in `animal_coef`. The fitter orders the source by response and
uses the existing Gaussian coefficient likelihood. Ordinary
`extract_Sigma` reports the named relationship source and both
factors of the coefficient covariance. Ordinary `predict` uses
the fitted conditional means.

## 3a. Decisions and Rejected Alternatives

Phylogenetic strength is estimated by default and animal strength
is fixed at one. Both accept an explicit fixed `rho`. For interior
strength the diagonal stays the same and only the off-diagonal
entries are attenuated. Dense slope-only endpoints at one retain
R's historical `1e-8` diagonal adjustment. The existing ordinary
`kernel_coef` endpoint keeps its supplied covariance.

## 4. Files Touched

The response kernel parser and fitter reuse the existing coefficient
markers. The ordinary fitting help, API reference, paired guide and
README describe the new routes. Paired checks are in
`tools/r_oracle/response_coefficient_relationship.R` and
`tools/r_oracle/response_coefficient_relationship.jl`.

## 5. Checks Run

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
All 135 paired checks passed on eight fits. Another 46 native
checks, 490 exact residual checks and 467 simulation checks passed.
Both exact tutorials ran and rendered in fresh sessions. Their
largest difference over the reported quantities was 1.43e-7. The
Julia site verified seven source hashes, 39 rendered pages and 25
navigation targets. The public fitting reference links to both
formulas. The existing R pkgdown pages were checked.

## 6. Tests of the Tests

One source entered Julia in reverse label order. Predictions were
compared by unit and response, and the test compared the full
coefficient covariance formed from the two extracted factors.
Separate tests reject unidentified phylogenetic attenuation and
estimated animal attenuation. The endpoint checks resolve the
diagonal adjustment directly.

## 7a. Issue Ledger

Six cases bring the ledger to 331 cases across 77 of 284 entries.
The other 207 entries have no scoped case. The inventory checker
detects removal of a pinned export or S3 method.

## 8. Consistency Audit

For the wide example, the fixed mean is shared within response
metadata groups. The order of an input row has no effect on the
keyed prediction comparison. An extra animal source label is
allowed, and only the observed response labels enter the fit.

## 9. What Did Not Go Smoothly

The first wide oracle formula included a fixed intercept per response
alongside random response intercepts. Pinned R refused the overlap.
The verified example instead fits a coarser mean using response
metadata, so both fits estimate the same model.

## 10. Known Residuals

Inverse inputs, pedigrees and trees require input-specific checks.
Nine pinned R probes show that the dense inverse endpoint retains the
ridge and that sparse inverse, pedigree and tree endpoints use their
precision directly. A Julia prototype recovered the selected
covariance from the full precision and matched all 18 matrix and
likelihood checks. Optimizer verdicts, coefficient inference and
unverified families remain open.

## 11. Team Learning

Check the response-label mapping and the two covariance factors
before checking predictions. DRM received the distinction between
dense and sparse endpoint conditioning. The two lanes track point-fit
and convergence evidence independently.

Memory receipt: D-392. Golden Set: default and fixed attenuation,
an extra animal label, reversed matrix order, the slope-only ridge,
and wide response metadata.

## 12. Cross-Product Coverage

Verified Gaussian long dense `vcv` and `A` and a wide dense
phylogenetic fit with response metadata.

`does NOT cover`

Public inverse, pedigree, tree or spatial coefficient fitting,
interval coverage, or final package acceptance.
