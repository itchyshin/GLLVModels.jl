# NB1, Delta and ordinal variational fits in both data layouts

## 1. Goal

Show how to reproduce the rank-two NB1, Delta Lognormal, Delta
Gamma and ordinal probit fits with either input layout.

## 2. Implemented

The worked examples now show native R long formulas and keyed
reshapes for Julia's wide variational formulas.

## 3a. Decisions and Rejected Alternatives

Keep the family settings and the original measured zeros. Ordinal
codes remain tied to their response. The include policy retains
the same positions for missing outcomes.

## 4. Files Touched

The examples are in `docs/src/gllvmtmb-parity.md`. Exact snippets,
fit outputs and standalone HTML are in
`../gllvm-runtime/va-mixed-reader-long-1230/`.

## 5. Checks Run

NB1 retains 1,400 positions with 1,391 measurements. Each Delta
fit retains 1,155 with 1,146 measurements. Ordinal probit retains
1,470 with 1,461 measurements. The maximum R layout bound
difference is 2.48e-8. All 44 Julia assertions passed.

## 6. Tests of the Tests

Check measured values by fitted unit and response index. Count
the measured zeros separately. For ordinal probit, compare the
reported number of threshold spacings with each response's
observed categories.

## 7a. Issue Ledger

The paired examples contribute to DOC97. Nine assigned API keys
remain with their owners.

## 8. Consistency Audit

The R comparisons check the fitted observation grid and the
family-specific estimates. The Julia comparisons check that
reshaping reversed long data recovers the wide input and fit.

## 9. What Did Not Go Smoothly

The initial NB1 fixture check inherited a positive-count
assertion from a truncated-count example. NB1 includes zeros.
The corrected check compares each actual count and the number
of measured zeros. A check variable also shadowed the input
table. Giving the measured vector its own name restored the
mask comparison.

## 10. Known Residuals

The final integrated Documenter and pkgdown checks remain pending.

## 11. Team Learning

Measure the retained and fitted row counts independently.
The data key check catches row shifts before they can affect
the family-specific comparisons.

## 12. Cross-Product Coverage

This covers the four rank-two variational fits in the paired
examples. It does NOT cover direct long Julia variational
formulas, other estimators or the final site builds.
