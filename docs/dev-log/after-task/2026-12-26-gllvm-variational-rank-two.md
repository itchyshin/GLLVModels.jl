# Rank-two binomial variational fitting

## 1. Goal

Provide the pinned R rank-two Binomial variational workflow through
ordinary wide `gllvm`, with matched objectives and ordination.

## 2. Implemented

The opt-in Binomial route fits two latent axes with a full variational
posterior covariance per unit. The summary retains both log Cholesky
diagonals and the strict lower entry. The score extractor uses the
covariance diagonal for conditional posterior SD. Three or more axes
are refused at the public admission boundary.

## 3a. Decisions and Rejected Alternatives

A diagonal posterior is an inadequate substitute for the checked
rank-two objective. Each site's score mean and Cholesky coordinates
are optimized first. The outer gradient holds those fitted coordinates
fixed. The low-level diagonal Binomial route remains available with
the same defaults.

## 4. Files Touched

The full-covariance solver lives in `src/va_rank_two.jl`, with fitting
and score dispatch in `src/r_api_fit_display.jl`. The paired checks are
`tools/r_oracle/variational_rank_two.R` and `tools/r_oracle/variational_rank_two.jl`.
The public API reference links to the paired rank-two example.

## 5. Checks Run

Pinned R was `217a2e6b3408e050da44018af4387ef4a8a3dc96`. The Julia
base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`. All 80 new
paired checks passed, plus 182 existing rank-one Binomial VA checks.
Across both fits, the largest absolute differences were 3.25e-9 for
the ELBO, 1.44e-5 for the implied response covariance, 2.29e-5 for the
aligned posterior means and 3.74e-6 for posterior SD. Both exact
tutorials ran and rendered. Their largest difference was 4.78e-6.
The strict Julia site checked eight source hashes, 39 pages and 25
navigation targets. The rank-two, grouped and score reference links
passed. The existing local R reference pages were checked.

## 6. Tests of the Tests

The tests evaluate the Julia objective at the retained R coordinates.
They verify site and outer gradients against automatic differentiation,
including the small-variance expansion and a stable large-logit value.
Nonzero off-diagonal entries and the score-by-loading product catch
a diagonal substitute or inconsistent sign changes.

## 7a. Issue Ledger

Ten cases bring the ledger to 394 verified cases across 105 of 284
entries. There are 179 entries without scoped checks. Deleting a
pinned export or S3 method fails the inventory test.

## 8. Consistency Audit

Marginal posterior SD comes from the entire corresponding row of the
lower Cholesky factor. The point summary keeps the separate Cholesky
coordinates in the order used by R. Score labeling preserves fitted
order, and the explicit R format reproduces positional labels.

## 9. What Did Not Go Smoothly

The first test expected an argument-validation error from an extra
argument to `nobs`. Julia has no method for that call. The revised
test checks the supported one-argument count against R and compares
the measured cell count separately.

## 10. Known Residuals

The public variational route implemented here covers Binomial logit.
Separate Poisson probes matched complete and masked rank-one fits
and a masked rank-two fit within 9.5e-9. A single exact Gaussian
per-response likelihood fit matched R's rank-one Gaussian ELBO
within 1.04e-9. Pinned R refused constant posterior SD in that Gaussian
fit. These are scratch comparisons for future implementation. The
public Poisson and Gaussian routes, other families and VA-Wald
remain open.

## 11. Team Learning

Match the axis-invariant covariance before comparing individual
coordinate columns. The cross-lane note records why conditional
posterior SD requires the full Cholesky row.

Memory receipt: D-392 and the GLLVM rank-two variational agent log.
Golden Set: binary and grouped fits, independent derivatives, fitted
unit IDs and explicit rank and rotation refusals.

## 12. Cross-Product Coverage

The tested route uses Binomial logit with complete Bernoulli data
and grouped counts with retained missing cells at rank two. The
rank-one regression exercises complete and grouped cases and preserves
the existing objective and display contract.

`does NOT cover`

Poisson or other variational families, VA-Wald intervals, broader
scientific calibration or final two-site acceptance.
