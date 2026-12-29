# Masked Poisson variational example in both data layouts

## 1. Goal

Show how to fit the same two-axis Poisson variational model when the
input starts wide or long, including a unit with no measured responses.

## 2. Implemented

The guide now gives the native R long formula and a keyed Julia pivot
that feeds the ordinary quoted wide formula. The pivot preserves each
unit-response pair and its missing value.

## 3a. Decisions and Rejected Alternatives

Keep the same rank, family, and include policy. Julia still takes the
wide formula for this model. The pivot checks that the long input has
one row per unit-response pair before building the response columns.

## 4. Files Touched

The user-facing example is in `docs/src/gllvmtmb-parity.md`. The
executable blocks and their outputs are saved in
`../gllvm-runtime/va-poisson-reader-long-1230/`. The reader ledger
and engineering log record the checks.

## 5. Checks Run

Both R builds retain 1,050 positions and measure 1,041 counts. The
R layouts agree within 2.77e-9 on the evidence lower bound and
1.81e-6 on the loading covariance. The exact R reader blocks reproduce
those covariance matrices. All nine exact Julia checks pass, and the
standalone HTML contains both layouts in both languages.

## 6. Tests of the Tests

The R check builds the actual fitted mask using the engine's unit and
response indices. The Julia check reverses the long input rows before
pivoting, then reconstructs the original table exactly. The check also
verifies that the wholly unmeasured unit has prior mean zero and SD one.

## 7a. Issue Ledger

The new paired reader example contributes to DOC97. The nine assigned
API keys remain open and the final integration run has not started.

## 8. Consistency Audit

The two Julia entry recipes give identical objectives and posterior
summaries after pivoting. Julia's loading covariance differs from the
pinned R wide fit by at most 2.25e-6. The report uses loading covariance
to compare results independently of latent axis signs.

## 9. What Did Not Go Smoothly

The first R harness assumed that the returned score labels were the
original unit IDs. The pinned fit reports positional labels. The
corrected check verifies the input mask in the fitted cell order and
uses those positions to check the wholly unmeasured unit.

## 10. Known Residuals

The standalone preview is current. The full Documenter and pkgdown
builds remain part of the final integrated run.

## 11. Team Learning

Comparing fitted sample counts is insufficient for a masked-data
tutorial. Check the identities of the fitted missing cells and keep a
wholly unmeasured unit in the example to exercise the retained grid.

## 12. Cross-Product Coverage

This check covers the rank-two masked Poisson variational example.
It does NOT cover a direct Julia long variational formula, additional
families or the final site builds.
