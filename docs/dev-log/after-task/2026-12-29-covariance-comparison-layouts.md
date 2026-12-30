# Compare fitted Gaussian covariance from either table layout

## 1. Goal

Show the same covariance comparison from the wide and long formulas
for a Gaussian model with one loading axis and a separate unit
variance for each response.

## 2. Implemented

The retained long fit now supports the named covariance table and
its point comparison against a reference. It uses the same table
code as the wide fit. The guide shows both layouts with a shared
downloadable fixture.

## 3a. Decisions and Rejected Alternatives

The long example retains the fitted response names and uses the
same small fixed observation SD as the verified wide example.
The reference has distinct off-diagonal entries and uses reversed
response names so an accidental positional comparison would fail.

## 4. Files Touched

The covariance table helpers and the retained long methods are in
`src/`. The paired example is in `docs/src/gllvmtmb-parity.md`.
The reference reuse and comparisons are checked by the paired
Julia test and a package regression.

## 5. Checks Run

Both R builds produced eight byte-identical reference files. Julia
passed 431 paired assertions and four package checks. The largest
absolute difference from the pinned R estimates was 1.48e-6 across
the covariance and correlation entries. The standalone guide
rendered both formulas and the reference comparison.

## 6. Tests of the Tests

The tests change the reference labels while keeping the same matrix
and verify that every off-diagonal truth entry changes. A package
check reconstructs the total diagonal from the shared and
independent components.

## 7a. Issue Ledger

This adds scoped cases to the point covariance table and comparison
keys and contributes to the paired-layout documentation check. The
nine assigned keys remain open.

## 8. Consistency Audit

Both fits compare covariance and correlation by response name.
Covariance and correlation use different scales. The tests check
signed differences, absolute differences and comparison status.

## 9. What Did Not Go Smoothly

The prior example supplied a diagonal reference while displaying
off-diagonal rows. All corresponding reference entries were zero,
so that example could not detect a label-order mistake.

## 10. Known Residuals

The final package and site checks are still pending. This guide
uses complete Gaussian data and reports point estimates.

## 11. Team Learning

A named comparison needs distinct values in the entries displayed.
An off-diagonal example with a diagonal reference cannot exercise
the label lookup.

## 12. Cross-Product Coverage

This verifies the two formula layouts on the checked Gaussian unit
covariance. It does NOT cover uncertainty intervals, plot outputs
or additional covariance tiers.
