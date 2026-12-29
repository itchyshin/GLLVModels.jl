# Wide Gaussian response kernels with column metadata

## 1. Goal

Fit the same Gaussian coefficient model through ordinary Julia
`gllvm` and pinned R `gllvmTMB`, using wide or long data and
response metadata.

## 2. Implemented

Wide `responses(...)` accepts `kernel_coef` and a keyed
`column_data` table. Long formulas accept the same metadata, keyed
by the selected response column. The wide and long routes build
the fixed design in response and unit order and use the existing
response-kernel likelihood.

## 3a. Decisions and Rejected Alternatives

A metadata term such as `pathway & x` gives one slope per pathway.
A bare wide predictor gives one slope per response. Use
`shared(x)` for a common slope. Wide `kernel_slope` is refused,
as it is in R. The equivalent slope-only coefficient model
uses `kernel_coef(0 + x | response, K = K, rho = 1)`.

## 4. Files Touched

`src/r_api_response_kernel_design.jl` aligns the tables and builds
the fixed and random designs. The quoted kernel routes call it
from `src/r_api_response_kernel.jl`. The R and Julia public
fixtures, native tests, API reference and paired tutorial cover
the new route.

## 5. Checks Run

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia lane was based at `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
The 88 public comparisons cover eight fitted cases, including both
covariance bars on both metadata layouts. The wide and long
fits agree on six fixed design columns and their names. The
largest likelihood difference against R was 3.32e-9. All 63
previous paired response-kernel checks, 13 long native checks,
12 new wide native checks and 17 neighbouring kernel checks passed. Both exact tutorial
calls ran and rendered with a maximum difference of 5.66e-8.
The Julia site verified seven source hashes, 39 pages and 25
navigation targets. The API link and the existing local R
pkgdown help for column metadata were checked.

## 6. Tests of the Tests

The Julia fixtures reverse the metadata table. A native regression
also reverses the wide unit rows and measurement columns together
while keeping the kernel labels in their supplied order. The
legacy `traits(...)` and `trait` spellings give the same likelihood. The two R
metadata layouts give different estimates of kernel strength.
The tests compare the six fixed design columns before comparing
fitted quantities. In the native checks, duplicated keys,
overlapping metadata names, and a metadata term inside
`shared(...)` are refused.

## 7a. Issue Ledger

Four new scoped cases bring the ledger to 294 cases on 73 of
284 pinned keys. The new rows cover the public fitter, the wide
response marker, kernel coefficients and the covariance extractor.

## 8. Consistency Audit

The interleaved pathway layout gives interior estimated values
near 0.657 and 0.596 for the full and diagonal basis covariances.
The contiguous layout gives estimates near zero. Both variants
are useful because passing the interior case alone says little
about the fitted boundary.

## 9. What Did Not Go Smoothly

The initial Julia test omitted parentheses around `x:pathway`
in a sum, so the quote parsed as a range expression. The
tutorial uses Julia's `pathway & x` spelling. The coefficient
name code initially treated an empty list of intercept names
as a label. The full design comparison caught that.

## 10. Known Residuals

The local R naming candidate still uses the synthetic key
`trait` with wide `responses(...)` and `column_data`. The
paired guide shows that spelling. Julia uses `response`.
The route covers complete Gaussian measurements and a numeric
random basis constant within units. Incomplete measurements,
further post-fit paths and the full Julia suite remain open.

## 11. Team Learning

Align pivoted tables by response and unit before comparing
their fixed designs. In this fixture the wide and long R fit
arrays differed in order even though their design and fitted
results agreed. The DRM lane received this check.

Memory receipt: D-392. Golden Set: reversed metadata, shared
versus response-specific slopes, both basis covariance bars,
and interior and near-zero strength.

## 12. Cross-Product Coverage

The verified public cases cover complete Gaussian wide and
long data with one response kernel and keyed response metadata.

`does NOT cover`

Multiple response kernels, missing measurements, other response
families, or the broader final acceptance gates.
