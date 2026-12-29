# Variational summaries and Wald intervals in both data layouts

## 1. Goal

Show the Gaussian variational summary and fixed-effect intervals
after starting with either data layout.

## 2. Implemented

The summary guide adds an R long fit and a keyed long-to-wide
Julia recipe. The uncertainty guide now links to the rank-two
Gaussian example and shows the interval calls on both fits.

## 3a. Decisions and Rejected Alternatives

Keep the downloadable five-response summary fixture and the
existing masked rank-two Wald fixture. Select responses r3 and
r1 in that order at 90 percent in both layouts.

## 4. Files Touched

The examples are in `docs/src/gllvmtmb-parity.md`. The edited
sections, clean scripts and outputs are in
`../gllvm-runtime/va-report-reader-long-1230/`.

## 5. Checks Run

The summary fits keep all 700 measurements. In R, the widest
layout difference in the bound is 3.92e-11. The separate
rank-two comparison gives layout gaps of 7.81e-8 in covariance
and 6.97e-7 in interval endpoints. All 14 Julia checks pass.

## 6. Tests of the Tests

Compare the R interval row identities after accounting for the
formula prefix. Check the requested row order and verify that
the fitted uncertainty reports carry the uncalibrated flag.

## 7a. Issue Ledger

This advances DOC97. Nine assigned API keys remain open.

## 8. Consistency Audit

The Julia reshape gives identical reported estimates and text.
The checked Julia Wald endpoints agree with pinned R within
7.10e-7. The preview links to the rank-two fit example and
makes the download available from the summary page.

## 9. What Did Not Go Smoothly

The first check expected literal R interval labels to match
between layouts. The wide fit uses `traitr3` and the long
formula uses `responser3`. The comparison now checks the
response identities and original selector order.

## 10. Known Residuals

The final Documenter and pkgdown integration checks remain pending.

## 11. Team Learning

Map coefficient identities explicitly before comparing covariance
or intervals from different formula representations.

## 12. Cross-Product Coverage

This checks the Gaussian variational summary and the selected
masked rank-two Wald intervals. It does NOT cover other model
families, profile intervals or the final site builds.
