# Native R-style summary for retained NB2 fits

## 1. Goal

Compare the ordinary retained Julia NB2 summary with native R using
the same five-response data in wide and stacked layouts. Include
rank two, rank zero, missing responses and skipped standard errors.

## 2. Implemented

A retained NB2 log-link Laplace fit accepts
`summary(fit; rule = :gllvmtmb)`. The report gives named fixed
effects and Wald standard errors, unit covariance and communality,
and the original-grid counts when responses are missing.

## 3a. Decisions and Rejected Alternatives

The summary uses the retained grouped fit. The fixed-effect Wald
report selects its intercepts from the joint information for
intercepts, loadings and log sizes. Between-unit covariance is the
loading product. Communality adds the trigamma of each response's
NB2 size to its denominator. Responses in the same dispersion
group use the same fitted size.

## 4. Files Touched

The report method is in `src/r_api_count_missing.jl`. The
paired checks are in `tools/r_oracle/nb2_native_summary.{R,jl}`.
The README and API reference link the worked wide and long
formulas in `docs/src/postfit-tables.md`.

## 5. Checks Run

The archived and naming R builds each returned five reports
per layout. Their usual report uses a different fitted size
for every response. The include and drop fits score 393
measured responses from 400 original positions.
Julia passed 507 checks, including its separate shared-size fit.
The copied examples ran in both layouts, the standalone guide
rendered and Documenter resolved the method. The 591 binomial
and 454 Poisson summary regressions passed. The ledger has
1,332 checked cases across 275 of 284 names.

## 6. Tests of the Tests

The R oracle verifies each fitted size independently of the
summary. It checks that unit covariance has both response axes
and that communality applies the link residual to those same
response labels. The separate Julia shared-size fit checks that
the report indexes dispersion by group rather than by response.

## 7a. Issue Ledger

GA7 gains coverage for retained ordinary NB2 summaries. The R
wide drop count difference reproduces the already documented
Poisson and binomial behavior.

## 8. Consistency Audit

Rose checked the fit type, the grouped size convention and the
fixed block of the joint covariance. The R summary gives the
fixed-effect table and the latent covariance. The fitted size
is checked separately through the fitted object.

## 9. What Did Not Go Smoothly

The native R wide drop report uses its filtered 393-row table
as the total and gives zero drops. The long R report retains
400 original rows and seven drops. Both Julia layouts report
400 original rows and seven drops.

## 10. Known Residuals

This evidence does NOT cover boundary dispersion, predictor-informed
scores, AGHQ, variational fits or the native R printed layout.

## 11. Team Learning

Read the nuisance dispersion from the fitted model and compare
it separately. A matched loading covariance alone cannot
verify the communality denominator or fixed-effect Wald errors.

## 12. Cross-Product Coverage

The native R reference uses gllvmTMB at
`217a2e6b3408e050da44018af4387ef4a8a3dc96` and the response-naming
build at `870c1414`. It does NOT cover the R JuliaCall report or DRM.
