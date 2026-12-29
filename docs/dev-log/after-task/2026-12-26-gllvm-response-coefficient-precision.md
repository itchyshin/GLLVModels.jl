# Gaussian response coefficients from precision sources

## 1. Goal

Fit the checked inverse relationship, tree and pedigree models with
ordinary Julia `gllvm` and compare them with pinned R.

## 2. Implemented

The animal formula accepts dense and sparse `Ainv` and a pedigree
table. The phylogenetic formula accepts sparse `vcv` as a precision
matrix and an ultrametric tree. Matrices take their order from
`kernel_labels`. Trees and pedigrees carry their own labels.

## 3a. Decisions and Rejected Alternatives

Solve over all the precision rows and select the fitted response
covariance afterwards. Inverting a precision matrix after removing
unmeasured nodes would give the conditional covariance instead.
The dense inverse slope-only endpoint adds the same diagonal
adjustment as dense `A`. The sparse, tree and pedigree endpoints
use the selected marginal covariance directly.

## 4. Files Touched

The Gaussian coefficient parser and fitter delegate relationship
validation and marginal extraction to
`src/r_api_response_relationship.jl`. The public help and paired
guide explain the source choices. The paired tests live in
`tools/r_oracle/response_coefficient_precision.R` and
`tools/r_oracle/response_coefficient_precision.jl`.

## 5. Checks Run

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
All 140 paired fit checks, six public pedigree builder checks and
1,140 neighboring checks passed. Both exact tutorials ran in fresh
sessions and rendered. The largest paired tutorial difference was
2.30e-8. The Julia site verified seven source hashes, 39 pages
and 25 navigation targets. The tree and pedigree guide and its
API link passed. The existing R pkgdown references were checked.

## 6. Tests of the Tests

An unmeasured node in the sparse animal source is coupled to a
measured response. Reversing the labels and retaining this node
tests marginal selection and order at the same time. Separate
tests reject missing source labels, conflicting inputs and
nonpositive precision. The tree has an extra tip, and the Julia
pedigree rows are reversed relative to the R fixture.

## 7a. Issue Ledger

Seven cases bring the total to 338 cases across 79 of 284 entries.
The other 205 entries have no scoped case. Removing a pinned export
or S3 method fails the inventory check.

## 8. Consistency Audit

The paired point fits compare both covariance factors, likelihood,
residual scale and predictions by unit and response. The public
pedigree builders match R numerically in ordered ID coordinates.
R supplies dimension names and Julia supplies positional matrices.

## 9. What Did Not Go Smoothly

The endpoint ridge depends on the input representation. The
dense and sparse inverse tests start from the same animal covariance
and compare their fitted diagonals separately. This prevents the
tiny ridge difference from disappearing inside a likelihood tolerance.

## 10. Known Residuals

Spatial coefficient fitting, inference and wider class coverage
remain open. A probe used the same R mesh geometry in Julia and
matched the projected covariance and point likelihood at each of
three fitted R ranges. An independent profile of the same likelihood
matched R's estimated kappa within 9.93e-6. The ordinary spatial
fitting call remains open.

## 11. Team Learning

Compare an augmented precision-derived covariance after marginalizing
the unused nodes. A coupled unused node distinguishes conditional
and marginal selection even when the labels and shape are identical.
DRM received the regression design.

Memory receipt: D-392. Golden Set: an augmented sparse inverse,
an unused tree tip, a shuffled pedigree and the dense endpoint ridge.

## 12. Cross-Product Coverage

Verified long Gaussian animal inverse and pedigree sources and
phylogenetic sparse precision and tree sources. The earlier dense
and wide coefficient checks passed again.

`does NOT cover`

Public spatial coefficient fitting, interval coverage and final
package acceptance.
