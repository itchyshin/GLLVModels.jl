# Animal intercept formulas with a relationship matrix or pedigree

## 1. Goal

Fit the same Gaussian animal intercept models in R and Julia from
a labelled relationship covariance, precision or pedigree. Show
the wide and long calls and report the fitted response covariance.

## 2. Implemented

Ordinary Julia gllvm accepts animal_indep and animal_dep in both
formula layouts. It reads dense covariance, dense or sparse precision,
and pedigree IDs. A fixed rho controls dependence between groups.
The independent term can fit separate or common response variances.

## 3a. Decisions and Rejected Alternatives

Match the pinned order for conflicting inputs. A supplied pedigree
takes precedence over a covariance, then over a precision. Dense
input receives a small diagonal ridge. Sparse A follows the same
precision route as sparse Ainv. The fitter resolves the full pedigree
precision before selecting measured groups. These choices follow the
pinned intercept model and keep the standalone matrix fitters intact.

## 4. Files Touched

Julia formula and source resolution, public help, README, the parity
guide and native and paired tests. The R candidate adds a paired
animal example to its structured-source article.

## 5. Checks Run

The pinned R and both naming-candidate spellings each passed 38
fitted cases and three refusals. The two naming-candidate report sets
are byte identical. All 1,026 paired Julia comparisons and 45 native
regressions passed. The clean animal tutorial passed ten checks. The
Julia site rendered 39 pages with 25 verified navigation targets.
The R site audit verified 369 pages and equal likelihoods for the two layouts.

Pinned R is 217a2e6b3408e050da44018af4387ef4a8a3dc96. The Julia
candidate is based on f2655ddc089f1619e3d5a03acbbef1c1f2571f16.

## 6. Tests of the Tests

The provider fixtures have unequal diagonals and reversed labels.
Select different matrices in the competing-source cases so an
incorrect precedence changes the likelihood. Check the effective
sparse covariance independently of the raw precision. A pedigree
member without measurements exercises the marginal covariance
in both the pedigree and supplied-precision calls.

## 7a. Issue Ledger

Three rows cover the two animal intercept fits and their named
response covariance. The ledger has 1,076 scoped cases on 204 of
284 pinned keys. The export and S3 deletion controls passed.

## 8. Consistency Audit

The paired comparisons check likelihood, measured cell count, fixed
effects, residual scale, effective relationship covariance and
the labelled covariance across responses. Both layout examples use
the same unit and response labels. The shared response covariance
report uses the fitted phylogenetic tier in both packages.

## 9. What Did Not Go Smoothly

Four strict optimizer checks stopped at the gradient gate on the
sparse dependent fit, across the two layouts and both sparse spellings.
At the public default the gradient was 9.55e-7 and the fit converged.
With g_tol=1e-8 the gradient decreased to 1.58e-7, which still exceeded
the requested tolerance. The two likelihoods agree within 6e-14.
The ordinary comparison uses the public stopping rule and keeps its
numeric comparison tolerances.

## 10. Known Residuals

Estimated rho, animal random slopes, missing responses and additional
family likelihoods remain open for this formula route. The full package
suite and wider API inventory are pending.

## 11. Team Learning

Covariance agreement needs separate checks at the provider and
response axes. Sparse fixed attenuation can change the effective
covariance while the raw precision in the fit remains unchanged.
Compare the termination verdict separately from the fitted likelihood.

Memory receipt: D-392.
Golden Set: both layouts and markers, distinct versus common
variances, dense and sparse inputs, pedigree precedence and one
unmeasured pedigree member.

## 12. Cross-Product Coverage

Complete Gaussian animal intercepts from a single labelled source
with a fixed level of attenuation.
<!-- check-after-task.R scope marker: does NOT cover -->
