# Executable mixed-family layouts in the R response guide

## 1. Goal

Give readers a working wide and long example with Gaussian, Bernoulli
and Poisson responses in the same model.

## 2. Implemented

The response-family article now runs both formulas on 300 units with
three observations per unit. The long data name families by a row
selector. The wide data name them by response column.

## 3a. Decisions and Rejected Alternatives

The earlier 60-unit demonstration reached a binary loading boundary.
The replacement uses 300 units and one loading-only latent axis.
Specifying `unique = FALSE` makes the modeled unit covariance explicit.
The mixed model still uses one trial per binary outcome and the usual
identity, logit and log links.

## 4. Files Touched

The R response-naming worktree changes the mixed-family section of
`vignettes/articles/response-families.Rmd`. DOC97 records the companion
formulas and local HTML proof. Scripts and pinned outputs are under
`../gllvm-runtime/mixed-reader-regular-1230/`.

## 5. Checks Run

The exact article chunks passed on both pinned R builds. Both layouts
are converged, preserve all 900 keyed cells and select the same family
for every cell. The largest gaps between layouts were 4.55e-13 in log
likelihood, 2.12e-9 in fitted response and 4.38e-10 in unit covariance.
The two builds wrote byte-identical prediction tables. The incremental
site matches all 382 live R inputs and retains all 369 HTML pages.

## 6. Tests of the Tests

The oracle checks the observations seen by the likelihood before
comparing predictions. For each family it applies the inverse link
independently. The binary rows retain a trial count of one. The site
audit verifies both executed formulas and the printed likelihoods
against the live source.

## 7a. Issue Ledger

DOC97 gains the regular mixed-family example. This change adds no
public API inventory keys.

## 8. Consistency Audit

The wide columns use `responses(...)`, while the long formula uses
`response` and `unit`. Existing article sections outside the mixed
example are byte-identical in the source. The rendered update stays
at the existing article URL and heading.

## 9. What Did Not Go Smoothly

The first checker tried to read a response-column field from the fit.
The verified replay uses the outcome vector supplied to TMB and keys it
by the retained rows. The HTML checker was updated to read pkgdown's
printed output prefix.

## 10. Known Residuals

The final full-inventory revision and its package and site checks
remain open. The site proof here covers one incremental article render.

## 11. Team Learning

Check family IDs and trial counts after pivoting a mixed response table.
Equivalent coefficient names and a similar likelihood can conceal a
family-to-column mismatch.

## 12. Cross-Product Coverage

This proof covers the native gllvmTMB wide and long examples on both
pinned R builds. It does NOT cover a Julia mixed-family fit on this
fixture, calibration of interval estimates or the R JuliaCall engine.
