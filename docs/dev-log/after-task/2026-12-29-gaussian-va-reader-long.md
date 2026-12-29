# Masked Gaussian variational fit in both data layouts

## 1. Goal

Show how to fit the same two-axis Gaussian variational model from
wide and long data while retaining unmeasured response cells.

## 2. Implemented

The guide adds the native R long formula and shows how to reshape
long input into the response columns used by Julia's ordinary
wide variational formula.

## 3a. Decisions and Rejected Alternatives

Use the same Gaussian family, separate response variances and
missing-response policy in all examples. The Julia reshape requires
one row per unit-response pair, including explicit missing values.

## 4. Files Touched

The worked example is in `docs/src/gllvmtmb-parity.md`. Scripts,
fit logs and the standalone render are in
`../gllvm-runtime/va-gaussian-reader-long-1230/`. The documentation
ledger and check log record the result.

## 5. Checks Run

Both R builds retain the same 1,080 positions and 1,071 measured
responses. The largest layout differences are 2.48e-8 in the
variational bound, 2.35e-5 in loading covariance and 3.73e-5 in
the fitted latent contribution. All ten focused Julia checks pass.

## 6. Tests of the Tests

The R comparison reconstructs the fitted response mask from unit
and response indices. The Julia comparison reverses the long
input before reshaping and checks that the original table comes back
exactly. Both checks verify the wholly unmeasured unit's prior scores
and the changed posterior SD on a partially measured unit.

## 7a. Issue Ledger

The example adds evidence to DOC97. The nine assigned API keys
remain with their owners.

## 8. Consistency Audit

The Julia fit after the reshape gives the same variational bound,
loadings, scores and posterior SDs as the wide example. Julia's
loading covariance differs from the pinned R wide fit by at most
6.74e-6. Loading covariance and fitted latent contributions allow
comparison independently of the orientation of the two axes.

## 9. What Did Not Go Smoothly

The first R process lacked its compiler on the search path. Running
with the existing R environment resolved that failure. The first
Julia comparison used the R summary's field structure. Reading
the bound from the Julia fitted object corrected the check.

## 10. Known Residuals

The example uses a complete grid of keys and a partial grid of
measurements. The final integrated Documenter and pkgdown builds
remain pending.

## 11. Team Learning

A reshape of long input can reproduce the original fit even when
the input order changes. Verify the measured cell identities before
comparing posterior quantities.

## 12. Cross-Product Coverage

This check covers the two-axis masked Gaussian variational model
and its posterior reports. It does NOT cover a direct long Julia
variational formula, other families or the final site builds.
