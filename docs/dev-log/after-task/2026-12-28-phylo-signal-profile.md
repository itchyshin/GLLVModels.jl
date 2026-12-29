# Profile the diagonal phylogenetic share

## 1. Goal

Pair the public phylogenetic signal curve on a complete Gaussian
formula fit. Verify the grid, the constrained likelihood and the
reported share against pinned R.

## 2. Implemented

The ordinary Julia formula accepts a phylogenetic latent component
with a unique diagonal and an independent diagonal at the same
grouping level. The profile fixes twice the difference between
their two log standard deviations for the selected response. Every
other likelihood coordinate remains free, including the loadings.

## 3a. Decisions and Rejected Alternatives

The profile's estimate is the diagonal phylogenetic share. The total
point extractor includes the phylogenetic loading covariance. Pinned
R can attach limits for the diagonal share to a total point estimate.
The Julia curve carries its own estimate and bounds for the same share.
The positional Julia raw-scale profile retains its established meaning.

The R grid uses interpolated signed-root deviances. Julia solves at
each grid coordinate. The sampled objectives and bounds can differ
by the interpolation error.

## 4. Files Touched

The crossed phylogenetic formula adapter now calls the retained
Gaussian source model for the additional covariance specification.
The profile implementation, pinned oracle, help, paired guide and
example CSV cover the public curve and its two different point targets.

## 5. Checks Run

All 25 paired and 79 neighboring Wald checks passed. Both clean wide and long examples ran. The local Julia site passed 39 rendered pages and 25 navigation targets. The paired guide, exact help signature, download and report links were checked.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local changes.

## 6. Tests of the Tests

Refit the constrained model independently in R at each grid point.
Compare the accelerated and dense Julia objectives and gradients at
the fitted point and at moved parameters. Check the total and diagonal
shares separately. A stricter R fit checks the independent optimizer
comparison near a small variance component.

## 7a. Issue Ledger

One scoped case brings the inventory to 1,175 cases on 249 of 284
pinned keys. The key inventory deletion controls passed.

## 8. Consistency Audit

On the balanced fixture, orthonormal cluster means and within-cluster
contrasts split the marginal likelihood. Rotating the cluster means
by the kernel eigenvectors yields one small covariance block per
observed group. The checked objectives agree within 1e-9 and the
gradients within 1e-7. The profile refits agree with R's independent
constrained objectives within 2e-5 on the guide grid. The third
response has fitted diagonal share 0.3258 and total share 0.6087.

## 9. What Did Not Go Smoothly

The first profile used the dense marginal for each constrained fit.
The balanced block calculation reduced this repeated work. The
fixture's default R stopping point also left a 2.4e-6 marginal
likelihood gap. Tightening R's stopping tolerance reduced that gap
below 4e-10 without changing the test threshold.

## 10. Known Residuals

The public profile covers the declared complete Gaussian source model.
Unbalanced fits use the dense fallback. Further paired tests are needed
for unbalanced likelihood profiles, other formulas and other response
families. The full package suite remains open.

## 11. Team Learning

Read the coordinates that the profile constrains before matching it to
a fitted point table. An interval around a fitted diagonal share cannot
be interpreted as uncertainty around the total phylogenetic share.

Memory receipt: D-392 and the local 2026-12-28 AGENT_LOG entry.
Golden Set: three-response Gaussian composition, exact constrained
refits, dense replay, fitted diagonal and total signal.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to profiling the total
phylogenetic share, calibration, held plots and unmeasured fit classes.
