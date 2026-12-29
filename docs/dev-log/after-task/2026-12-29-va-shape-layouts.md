# Student-t and Tweedie variational fits in both data layouts

## 1. Goal

Show how to fit the same two-axis Student-t and Tweedie models
from wide and long data with fixed or estimated family shape.

## 2. Implemented

The guides give native R long formulas and keyed reshapes for
Julia's wide variational formulas. Both layouts use the same
family settings.

## 3a. Decisions and Rejected Alternatives

Preserve the original Student-t degrees of freedom and Tweedie
power settings. Keep the include policy and check that the fixed
models omit the estimated shape coordinates from their reports.

## 4. Files Touched

The worked examples are in `docs/src/gllvmtmb-parity.md`. Scripts,
fit logs, numerical outputs and standalone previews are in
`../gllvm-runtime/va-shape-reader-long-1230/`.

## 5. Checks Run

Each Student-t fit retains 1,680 positions and uses 1,671 measured
values. Each Tweedie fit retains 1,400 positions and uses 1,391
measured values, including 147 measured zeros. The maximum R
layout differences in the variational bound are 1.85e-8 for
Student-t and 3.05e-9 for Tweedie. All 42 Julia checks passed.

## 6. Tests of the Tests

Compare the observations by fitted cell index. The Student-t
degrees of freedom and Tweedie power have seven working
coordinates when estimated and none when fixed. Check the
remaining dispersion block separately in each fit.

## 7a. Issue Ledger

The paired examples contribute to DOC97. Nine API keys remain
assigned to existing work.

## 8. Consistency Audit

Check posterior scores and SDs for the same fit after reshaping,
including the prior scores for the wholly unmeasured unit.
Compare the loading covariance across independently fitted models.

## 9. What Did Not Go Smoothly

The fixed and estimated fits return different parameter inventories
by design. The comparison checks the fixed cases separately,
including the seven remaining dispersion values.

## 10. Known Residuals

The final integrated Documenter and pkgdown builds remain pending.

## 11. Team Learning

Check that a fixed setting changes the estimated parameter list
as intended. Agreement in the likelihood alone cannot verify
whether a family shape was fixed or estimated.

## 12. Cross-Product Coverage

This check covers the stated rank-two Student-t and Tweedie
examples. It does NOT cover direct Julia long variational
formulas, other Tweedie approximation settings or the final
site builds.
