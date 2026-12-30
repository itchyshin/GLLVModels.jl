# Wide and long loadings-only Poisson quadrature

## 1. Goal

Fit the same loadings-only Poisson quadrature model from either data
layout, and show both ordinary formulas in the post-fit guide.

## 2. Implemented

The wide Julia `responses(...)` formula accepts an explicit `aghq`
request on the Poisson route. It uses the existing fitter and passes
missing counts through to that fitter's observation mask.

## 3a. Decisions and Rejected Alternatives

Use the same one-axis model as the ordinary long example. With
quadrature omitted or explicitly disabled the wide formula still fits
by Laplace. The existing nested variance-profile draft remains
responsible for the separate model with unique variance.

## 4. Files Touched

The formula route and docstring are in `src/r_api.jl`. The post-fit guide
shows both layouts in both languages, with paired checks under
`tools/r_oracle/poisson_aghq_formulas`.

## 5. Checks Run

Both R builds returned byte-identical prediction tables. The R wide
and long likelihoods agree within 5.69e-14. Julia passed 32 focused
checks and 67 neighboring ordination and criterion checks. The largest
Julia-to-R link gap was 4.43e-6 across 330 predictions. The paired guide
rendered with the wide and long examples in both languages.

## 6. Tests of the Tests

Before the change the wide fit refused the `aghq` keyword. The masked
case distinguishes 160 measured counts from 165 prediction positions,
including a fully unmeasured unit. The comparison aligns fitted links
by original unit and response. The default route is checked explicitly.

## 7a. Issue Ledger

This extends the ordinary Poisson formula and prediction rows. The
status refresh observed unchanged heads on #2190, #2185, #2065 and
#2110. The draft successes are guard checks, with the package suites
skipped. The #2065 shard remains failed. All nine owner keys stay open.

## 8. Consistency Audit

The two layouts include the same measured counts and retain the same
prediction grid. Tests compare node count, likelihood and cell-level
link predictions separately.

## 9. What Did Not Go Smoothly

The generic wide formula check treated the quadrature request as a
fitter option reserved for a kernel. The wide route now passes the
request to the ordinary Poisson fitter.

## 10. Known Residuals

The full package and site checks still require the final integrated
revision after the remaining owner work.

## 11. Team Learning

Check which integration method was actually used. Agreement of wide
and long fitted values alone can miss a shared fallback to Laplace.

## 12. Cross-Product Coverage

This covers the ordinary one-axis Poisson fit, both layouts, and
complete and masked outcomes. It does NOT cover nested quadrature,
new family routes or weighted quadrature.
