# Gaussian coefficients with a response kernel

## 1. Goal

Fit pinned R's Gaussian response-column kernel slopes and coefficients
through Julia's ordinary fitting and covariance calls.

## 2. Implemented

Long quoted `gllvm` formulas now admit `kernel_slope` and `kernel_coef`.
The kernel indexes response columns. A bar with `|` fits a full basis
covariance and a bar with `||` fits a diagonal basis covariance. Omit
`rho` in `kernel_coef` to estimate the strength, or supply a number to
fix it. The covariance extractor returns the fitted basis order and
source labels.

## 3a. Decisions and Rejected Alternatives

The Gaussian likelihood projects into the random coefficient basis.
The remaining coordinates contribute independent Gaussian noise.
The two parts share the fixed mean and residual variance. The fit
keeps the kernel's diagonal as supplied. A separate earlier Julia
source fitted kernels over measurement-unit groups, so that source
does not represent this model.

## 4. Files Touched

`src/r_api_response_kernel.jl` contains the fit and its extractors.
`src/r_api_kernel_formula.jl` routes the quoted formula. The paired
scripts are `tools/r_oracle/response_kernel_coefficients.R` and
`tools/r_oracle/response_kernel_coefficients.jl`. The native test,
public fitting help, paired tutorial and API reference cover the new
route.

## 5. Checks Run

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia lane was based at `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
R's five reported likelihoods agreed with a direct Gaussian covariance
calculation within 2.4e-12. Julia passed all 63 public checks, 13
new native regressions and 92 existing regressions. The largest
paired likelihood difference was 8.61e-12 and the largest basis
covariance difference was 5.10e-7. Both exact tutorial calls ran in
fresh processes and rendered, with a largest difference of 3.39e-7.
The local Julia site verified six source hashes, 39 pages and 25
navigation targets, including the new link from the API reference.
The existing local R pkgdown kernel help was checked.

## 6. Tests of the Tests

One check permutes response labels and kernel rows and columns together.
Other checks exercise a duplicate response and unit pair, incomplete
long data and a diagonal kernel with unidentified attenuation. The
paired fixture includes nonuniform marginal scales. Multiplying the
whole kernel by `rho` instead of only the off-diagonal entries would
change the extracted matrix and fail the covariance check. Both engines refuse unnamed slope
kernels, logical coefficient predictors and fixed effects that
already span the coefficient basis.

## 7a. Issue Ledger

The checker lists 290 scoped cases across 73 of 284 pinned keys.
The new cases cover the two response-kernel constructors, the
ordinary long fitting route and the matching basis extractors.

## 8. Consistency Audit

Pinned R's raw-kernel slope model and its matching no-intercept
`kernel_coef` at `rho = 1` have identical likelihoods. Julia also
obtains the same likelihood and covariance through both spellings.
The estimated-strength test reached an interior value of about 0.63.
Both engines assign the explicit fixed scale 0.58 in the guide.

## 9. What Did Not Go Smoothly

The first public run caught a Julia scoping bug during result
construction. Distinct names now keep the fitted values separate
from the variables differentiated within the objective. A second
run caught an unqualified family name in the test itself. Both
issues were fixed before the reported checks.

## 10. Known Residuals

The tested route takes a complete long Gaussian grid and predictors
constant within each unit. R's wide response metadata, missing
measurements, further post-fit methods and the full Julia package
suite need separate verification. The pinned R wide fixtures are
ready. They check the design and outcomes by response and unit
under both an interior and a near-zero estimated strength. The
Julia likelihood passed 42 matrix-level checks on those designs,
with a largest likelihood difference of 3.32e-9. The wide formula
and metadata join still need to reach that likelihood.

## 11. Team Learning

Compute the marginal likelihood directly from the two reported
covariance factors before matching the fitter. In this case it
distinguished the response kernel from the measurement-unit kernel
and pinned the convention for fixed and estimated attenuation. The
DRM lane received the check.

Memory receipt: D-392. Golden Set: raw kernel slope, the equivalent
no-intercept coefficient basis, full and diagonal fixed coefficient
covariances, and an interior estimated kernel strength.

## 12. Cross-Product Coverage

The current check covers complete long Gaussian data with one
response kernel and unit-constant numeric predictors.

`does NOT cover`

Other families, incomplete and wide grids, full inference, or the
final package release gate.
