# Native R-style summary for retained NB1 fits

## 1. Goal

Compare the ordinary retained Julia NB1 summary with native R.
Use the same wide and stacked count data, with separate checks for
rank zero, missing responses and skipped standard errors.

## 2. Implemented

A retained log-link NB1 Laplace fit accepts
`summary(fit; rule = :gllvmtmb)`. The report gives the fixed effects
and Wald standard errors, fitted latent covariance, communality and
original-grid missing counts.

## 3a. Decisions and Rejected Alternatives

NB1 uses the dispersion in `Var(Y) = μ(1 + φ)`. The link residual
for communality is `log1p((1 + φ) / μ)`, with the fitted dispersion
group and the mean of the fitted conditional counts for that response.
Include uses the retained grid. Drop uses measured rows.

## 4. Files Touched

The summary is in `src/r_api_count_missing.jl`. The paired checks
are in `tools/r_oracle/nb1_native_summary.{R,jl}` and reuse the
NB1 training-frame inputs. The worked formulas are in
`docs/src/postfit-tables.md`.

## 5. Checks Run

Both R builds produced five reports per layout. The include and drop
fits score 355 measured counts out of 360 original cells. The complete
subset uses 351 measured counts from 117 units.
All 472 paired Julia checks and all 507 NB2 summary regressions passed.
The copied formulas ran in both layouts, the standalone guide rendered,
and Documenter resolved the shared report method. There are 1,335
verified cases across 275 of 284 API keys.

## 6. Tests of the Tests

The comparison checks the fitted dispersion and mean conditional count
by response before testing communality. It checks the two axes of the
latent covariance and treats a measured zero as an observation.

## 7a. Issue Ledger

GA7 gains ordinary NB1 summary coverage for wide and stacked fits.

## 8. Consistency Audit

The report uses the original training masks and the saved dispersion
groups. It reports latent covariance without folding the link residual
into that table. Rose checked the conditional mean and grouped dispersion
against the pinned R source and reviewed the wide-drop assertion.

## 9. What Did Not Go Smoothly

Both R builds reproduce the wide-drop metadata difference also seen
for Poisson and NB2. Their wide summary reports 355 total cells
after filtering. Julia reports the 360 original cells and five drops.

## 10. Known Residuals

This evidence does NOT cover weighted, structured or variational
NB1 fits, boundary dispersion, or the native R printed layout.

## 11. Team Learning

Comparing the NB1 and NB2 formulas makes an easy check for a wrong
dispersion scale. NB1 needs the conditional mean even when fitted
dispersion is available. NB2 uses its fitted size directly.

## 12. Cross-Product Coverage

This tests the native R/TMB reference at
`217a2e6b3408e050da44018af4387ef4a8a3dc96` and the response-naming
build at `870c1414`. It does NOT cover the R JuliaCall report or DRM.
