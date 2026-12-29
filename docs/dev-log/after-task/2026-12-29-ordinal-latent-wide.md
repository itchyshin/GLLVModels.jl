# Ordinal Laplace fits from wide and long data

## 1. Goal

Fit the ordinary loadings-only ordinal model from either layout.
Check both links and both response masks against the pinned R
likelihood and post-fit reports.

## 2. Implemented

The wide Julia formula accepts `ordinal_probit()` and
`ordinal_logit()` with a single `latent(1 | unit, d, unique = false)`
term. It uses the same Laplace fitter as the ordinary long formula.
An intercept-only formula still gives a fixed ordinal model.
Explicit `integration = :va` still selects variational probit.

## 3a. Decisions and Rejected Alternatives

The quoted formula supplies rank and response order. The existing
ordinal fitter scores the measured category codes and constructs
per-response cutpoints. Use the original response matrix with
`extract_cutpoints` to calculate its Wald errors. The wide
Laplace formula requires a loadings-only covariance.

## 4. Files Touched

`src/r_api.jl` routes the ordinal formula to the existing fitter.
The paired tests and fixture generator are
`tools/r_oracle/ordinal_latent_wide.{R,jl}`. A native regression
checks formula admission. The guide includes the existing 160-unit
synthetic probit data as a downloadable CSV.

## 5. Checks Run

All 140 paired checks passed for rank-one probit and rank-two
logit with complete and masked data. The archived and naming R
outputs are byte-identical. Pinned and Julia fits agree within
2.33e-8 in likelihood, 3.94e-5 in shared loading covariance and
5.00e-5 in conditional link prediction. The largest differences
for cutpoints and their Wald errors are 2.34e-5 and 1.88e-5.
All 24 native and 122 variational checks passed. The copied R
and Julia examples ran both layouts, and the standalone page
resolved the download link.

## 6. Tests of the Tests

The probes use a nonalphabetical formula order and reverse the
submitted long rows. The masked fits remove some cells and all
responses on one unit from the likelihood. The prediction tables
still have one position per original unit and response. Verify
the key set before comparing the predictors and masks. Compare
loading covariance after label alignment so an axis sign flip
does not change the result.

## 7a. Issue Ledger

Two cases bring the parity ledger to 1,329 scoped cases across
275 of 284 pinned keys. Both missing-inventory controls pass.
Structured ordinal and broader inference coverage remain open.

## 8. Consistency Audit

Rose checked the rank guard, the loadings-only requirement,
the explicit variational dispatch and the measured-cell mask.
The wide fit follows formula order. The long fit sorts labels.
The bare fit still uses the supplied matrix to identify
post-fit rows.

## 9. What Did Not Go Smoothly

A row count and individual prediction comparisons leave room
for a duplicated key. The separate key-set check confirms
each full-grid unit and response appears exactly once.

## 10. Known Residuals

This check does NOT cover unique ordinal variances, wide AGHQ,
structured ordinal covariance or factor-based category
encodings in Julia.

## 11. Team Learning

Check the fitted likelihood, label-aligned shared covariance,
and row-level predictors independently. Together they catch
layout and latent-coordinate changes that a single fit number
can miss.

## 12. Cross-Product Coverage

Both pinned native R and the naming build are compared with the
ordinary Julia formulas. This does NOT cover new R JuliaCall
or DRM behavior.
