# Masked Lognormal variational fit in both data layouts

## 1. Goal

Show how to fit the same two-axis Lognormal model from wide
and long data using the original positive measurements.

## 2. Implemented

The guide now shows the native R long formula and a keyed Julia
reshape that feeds the ordinary wide variational formula.

## 3a. Decisions and Rejected Alternatives

Keep the stated Lognormal family in both Julia calls. Supply the
original measurements and explicit missing cells in both layouts.
The Lognormal model applies the log transform during fitting.

## 4. Files Touched

The guide is in `docs/src/gllvmtmb-parity.md`. Executable snippets,
fit outputs and the standalone render are in
`../gllvm-runtime/va-lognormal-reader-long-1230/`. The documentation
ledger and the engineering log record the checks.

## 5. Checks Run

Each R fit retained 1,080 cells with 1,071 measurements. Both R
builds agree on the layout comparison. The variational bound
changes by 2.50e-9, loading covariance by at most 3.83e-6 and
fitted latent contributions by at most 1.80e-5. All 12 Julia
assertions passed.

## 6. Tests of the Tests

Reverse the long rows and check that the reshape reconstructs
the original data. Independently fit a Gaussian model to the
logged values. The sum of measured log responses is 5.7901 and
accounts for the difference between the two objective scales.

## 7a. Issue Ledger

This adds a paired guide to DOC97. The nine assigned keys remain open.

## 8. Consistency Audit

Julia gives identical fitted output from the wide input and the
reshaped long input. Loading covariance differs from the pinned R
wide fit by at most 2.66e-6. Both checks preserve the prior score for
the wholly unmeasured unit.

## 9. What Did Not Go Smoothly

The first Julia draft omitted the family in the reshaped call and
fit a Gaussian model to the raw measurements. The independent
objective and posterior checks caught it. The corrected long
call specifies Lognormal and passes both checks.

## 10. Known Residuals

The standalone rendered guide is current. The final integrated
Documenter and pkgdown checks remain pending.

## 11. Team Learning

A reshape can preserve every value while a changed fit option
changes the model. Check the fitted objective and posterior
separately from the transformed data.

## 12. Cross-Product Coverage

The example covers rank-two variational Lognormal fits with
retained missing cells. It does NOT cover a direct long Julia
variational formula, other families or the final site builds.
