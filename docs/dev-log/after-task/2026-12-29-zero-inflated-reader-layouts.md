# Zero-inflated response models in both data layouts

## 1. Goal

Show the complete-data Poisson, NB2 and grouped binomial
zero-inflated models from either input layout.

## 2. Implemented

The guide adds the three native R long fits and the matching
Julia long fits. The grouped Julia recipe constructs the
trial matrix by response and unit label.

## 3a. Decisions and Rejected Alternatives

Keep one count-process latent axis, the usual family links and
a structural-zero probability per response. Retain all original
binomial trial totals when reshaping the data.

## 4. Files Touched

The examples are in `docs/src/gllvmtmb-parity.md`. Their scripts,
fit outputs and standalone render are in
`../gllvm-runtime/zi-reader-long-1230/`.

## 5. Checks Run

The three fixtures preserve 360 Poisson, 600 NB2 and 360
binomial observations. The R fitted point predictions agree by
key to 9.52e-10 across layouts. The largest log-likelihood
difference is 1.60e-12. All 18 Julia checks passed.

## 6. Tests of the Tests

Compare the R predictions after sorting by unit and response.
In Julia, compare the retained trial matrix independently of
the likelihood and structural-zero probabilities.

## 7a. Issue Ledger

This adds paired documentation evidence to DOC97. The nine
assigned API keys remain open.

## 8. Consistency Audit

Both Julia layouts give the same likelihood on each fixture.
The checks also verify the loading covariance and, separately,
the NB2 dispersion. The rendered page preserves the existing
anchor for incoming links.

## 9. What Did Not Go Smoothly

The long binomial formula requires the unit columns and trial
matrix to share a label order. The guide builds the trial matrix
using a lookup on both labels rather than the long row order.

## 10. Known Residuals

These examples use complete data and the stated count-process
model. The final integrated website checks remain pending.

## 11. Team Learning

Two Bernoulli probabilities can agree while their trial totals
differ. Check the trial matrix and the fitted probability
separately.

## 12. Cross-Product Coverage

This checks both input layouts for the three complete
zero-inflated families on the specified fixtures. It does NOT cover
missing-response routes, different latent structures or final site builds.
