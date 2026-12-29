# Gaussian spatial fields through ordinary formulas

## 1. Goal

Fit the same standalone Gaussian spatial models in R and Julia on a
supplied mesh, with long and wide formulas and keyed training predictions.

## 2. Implemented

Ordinary `gllvm()` accepts `spatial_indep()`, `spatial_dep()` and
`spatial_latent()` on the checked complete Gaussian routes with fixed
`rho = 1`. Mesh coordinates follow fitted unit labels. The fit retains
response and unit keys for `predict()` and exposes the measured count,
likelihood and number of estimated coordinates. The paired guide uses
a shared set of measured values, mesh nodes and triangles.

## 3a. Decisions and Rejected Alternatives

The fitter takes the existing SPDE likelihood and optimizers. The latent
field scale is represented by the ratio of each loading to the common
precision scale. Its separate scale is therefore excluded from the
reported degrees of freedom. The Gaussian identity link is used as
fitted for conditional means. The legacy matrix predictor's response
clamp remains a separate interface contract covered by draft #1956.

## 4. Files Touched

The quoted Julia dispatcher and spatial fit adapter, the shared
latent likelihood, a native regression and the paired R and Julia
drivers. The reader changes include the paired structured-dependence
guide, three downloadable fixtures, README navigation and the temporal
reference entry for the earlier checkpoint.

## 5. Checks Run

There were 138 paired spatial assertions and four large-intercept
assertions. All 76 neighboring Julia SPDE assertions passed, including post-fit,
likelihood and binomial trial checks.
Both R naming paths used the same supplied mesh and produced matched
long and wide likelihoods. The clean tutorial likelihoods differ by
3.1e-9 with 48 measured values per layout. The R tutorial ran and rendered
from the exact paired code.

The Julia site rendered 39 pages and passed 25 navigation checks. The
rendered guide includes both formula layouts and all three fixtures.
The R site audit covered 369 pages. The final Julia site also passed
the temporal guide and download checks.

R pin 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia base f2655ddc089f1619e3d5a03acbbef1c1f2571f16.

## 6. Tests of the Tests

The paired test reverses the supplied mesh and the long input, compares
all entries of the implied covariance, and refuses a mesh with an
unmatched unit. Adding a large constant to each response leaves the
likelihood and covariance equal and adds those constants to the
predictions. The shared likelihood also passes a fixed-parameter
translation check independently of the optimizer.

## 7a. Issue Ledger

The three spatial formula exports gained scoped cases. The pinned R
likelihood and prediction methods gained separate training evidence.
While the site built, 18 temporal AIC checks and 11 AR1 profile checks
passed. The 90% profile endpoints differ by at most 8.4e-11. The full
inventory contains 1,112 scoped cases on 220 of 284 keys.

## 8. Consistency Audit

The independent review identified the Gaussian predictor limit in
the shared likelihood and matrix-interface reconstruction. The ordinary
Gaussian predictor uses the identity result while the existing matrix
response path retains its documented behavior. Conditional means and
implied covariance have different checks.

## 9. What Did Not Go Smoothly

One R start returned convergence with nearly zero latent loadings and
a log likelihood of −52.4171. Eight starts found the independent Julia
solution at −42.01224. Direct evaluation of the Gaussian covariance
at the R solution recovered its log likelihood. The paired R guide also
keeps the mesh's observation rows aligned with the long layout before
fitting the wide version.

## 10. Known Residuals

The checked routes use complete standalone Gaussian data and fixed
source strength. Estimated strength, additional covariance sources,
non-Gaussian spatial fits, fresh Julia prediction and uncertainty remain
separate. The full package suite and release-level reconciliation are open.

## 11. Team Learning

Compare the implied covariance rather than raw loadings when the spatial
field scale differs. A successful optimizer code can accompany a much worse
solution on the same data.

Memory receipt: D-392.
Golden Set: three Gaussian covariance modes, both layouts, compared
likelihood and covariance, shuffled labelled mesh, keyed measured values,
and a large shift in each Gaussian response.

## 12. Cross-Product Coverage

Complete 16-unit by three-response Gaussian training panels, a supplied
triangular mesh and fixed rho = 1. This does NOT cover a mesh constructor
comparison, irregular missing panels, fresh data, higher latent rank
or package-wide prediction.
