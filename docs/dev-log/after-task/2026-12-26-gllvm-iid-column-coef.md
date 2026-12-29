# Independent Gaussian coefficients through gllvm

## 1. Goal

Use ordinary Julia `gllvm` to fit the same independent
response-column coefficient models as pinned R.

## 2. Implemented

Long and wide Gaussian formulas accept `column_coef` with full
or diagonal covariance across the coefficient basis. Both use
the fixed design and response metadata workflow already used for
dense response kernels. The ordinary covariance extractor reports
an IID source, with ordered response names and basis terms.

## 3a. Decisions and Rejected Alternatives

The IID model has one covariance block per response. The
likelihood factors that block once per evaluation and applies it
to all responses. This uses the same projected likelihood as the
kernel model. Existing matrix calls keep their own fit and
standard-error behavior.

## 4. Files Touched

The ordinary formula dispatch and projected Gaussian fitter now
accept the IID source. The paired fixtures are
`tools/r_oracle/response_column_iid.R` and
`tools/r_oracle/response_column_iid.jl`. The native regression,
public fitting help and paired tutorial cover the new call.

## 5. Checks Run

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia ran from base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
All 33 paired checks and 10 new native checks passed. The
314 existing response-kernel, wide-metadata and matrix tests
passed. The largest paired likelihood error was 4.41e-13.
The largest basis covariance error was 7.94e-8. Both exact
tutorial calls ran and rendered, with a maximum difference
of 1.18e-7. The Julia site verified seven source hashes, all 39
pages and 25 navigation targets. The API link and the existing
local R pkgdown `column_coef` page were checked.

## 6. Tests of the Tests

The native fixture compares the fitted IID result with an
identity-kernel fit and the existing matrix fitter. The paired
fixture leaves room for a nonzero intercept–slope covariance.
The diagonal bar forces that entry to zero. The tests also
refuse kernel and attenuation arguments on the IID formula.

## 7a. Issue Ledger

Five new cases bring the ledger to 299 cases across 74 of
284 pinned entries. These cover the public fit, the
`column_coef` marker, the covariance output, the marginal
likelihood and the observed response count.

## 8. Consistency Audit

Both engines count 288 observed responses. The full basis
covariance uses 10 fitted parameters and the diagonal one uses
nine. They agree on the six pathway fixed-effect names and
estimates. The IID extractor has no fitted attenuation or
kernel matrix.

## 9. What Did Not Go Smoothly

The site was the longest check at about eight minutes. The
paired and native fit checks completed first, leaving time to
test the projected likelihood with incomplete measurements.

## 10. Known Residuals

The public route covers complete Gaussian data and a numeric
random basis constant within units. A separate pinned probe
kept predictors that vary by response and removed 21 measured
cells. Dropping those cells and retaining them masked gave
the same pinned point fits with 267 observed responses. The
Julia projected-likelihood pilot passed eight checks for this
case. The public entry point and retained positions still need
verification, as do coefficient uncertainty and the full
package suite.

## 11. Team Learning

An identity kernel is a useful control for IID covariance and
the fitted likelihood. The marginal point fit also gives a
separate reference when later testing missing-row bookkeeping.
The DRM lane received the masking result.

Memory receipt: D-392. Golden Set: full and diagonal bars,
wide and long response metadata, and the identity-kernel and
native matrix comparisons.

## 12. Cross-Product Coverage

The current fitted checks cover complete Gaussian long and wide
data with IID response columns and a shared numeric basis.

`does NOT cover`

Public incomplete-data handling, prediction, interval inference,
additional coefficient sources, or final package acceptance.
