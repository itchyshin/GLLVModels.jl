# Reduced-rank phylogenetic and animal intercept formulas

## 1. Goal

Fit the same reduced-rank Gaussian relationship models in R and
Julia through the ordinary formula entry points in wide and long data.

## 2. Implemented

Julia gllvm accepts phylo_latent and animal_latent as Gaussian
intercept terms. Their defaults are one axis and no separate response
variance. The terms accept an explicit rank, optional separate
variances, fixed rho and the previously checked relationship providers.
A rank name can bind a whole number in kernel_env.

## 3a. Decisions and Rejected Alternatives

Use the existing Gaussian kernel solver. Compare the fitted covariance
across responses because loading orientation can change while giving
the same model. The quoted source and rank values resolve from the
supplied environment. Existing rank selection and matrix-first
formulas retain their tested behavior.

## 4. Files Touched

The Julia quoted formula parser, help, README, paired guide and
native and paired tests. The R naming candidate documents the
same rank-two model in wide and long data. The API inventory
records the checked ordinary calls and response covariance.

## 5. Checks Run

All 306 paired and 67 native checks passed. Each pinned R and
naming-candidate run passed 18 fits and two rank refusals. Both
response naming spellings returned byte-identical reports.
The clean Julia tutorial passed 15 checks. The 369-page R site
audit verified the reduced-rank article and its paired likelihoods.
Julia rendered 39 pages, including both formula layouts and the
boundary explanation, and verified 25 navigation targets.

Pinned R is 217a2e6b3408e050da44018af4387ef4a8a3dc96.
The Julia candidate is based on f2655ddc089f1619e3d5a03acbbef1c1f2571f16.

## 6. Tests of the Tests

The tests check default rank one, a named rank two, separate
response variances and false, zero and fractional ranks.
The animal fit from a pedigree tests an alternative to supplying
a covariance. The exact legacy test exercises rank selection and
a separate public hurdle guard confirms that the ranked hurdle
route still receives its formulas.

## 7a. Issue Ledger

Three cases record the phylogenetic and animal formulas and the
labelled response covariance. The ledger has 1,082 scoped cases on
206 of 284 keys. Export and S3 deletion controls passed.

## 8. Consistency Audit

The comparisons align response labels on both covariance axes.
They check source type, fitted rank, unique variances, fixed
effects, likelihood, measured cells and residual scale. The
tutorial defines both input layouts on the same fixture.

## 9. What Did Not Go Smoothly

The tutorial animal fit reports a boundary on a response-specific
standard deviation in pinned R. The paired numerical checks still
pass. The rendered example explains the boundary and the closing
build verifies that note. The runnable code blocks stayed identical.

## 10. Known Residuals

Estimated rho, slope terms, broader response families and
structured point prediction have separate coverage work.
The full package suite and the rest of the API inventory
remain open.

## 11. Team Learning

A positive rank and the fitted covariance rank describe different
things once separate response variances are included. Check the
declared rank and the response covariance independently.

Memory receipt: D-392.
Golden Set: both formula layouts, default and named rank,
separate response variances, inverse and pedigree inputs,
labelled covariance, and rank refusals.

## 12. Cross-Product Coverage

Complete Gaussian reduced-rank relationship intercepts with one
source and fixed strength.
<!-- check-after-task.R scope marker: does NOT cover -->
