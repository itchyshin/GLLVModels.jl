# Spatial worked examples in wide and long data

## 1. Goal

Run the correlated wide formulas in the existing R spatial guide and
verify they fit the same three models as the long formulas, including
the independent reference.

## 2. Implemented

The spatial page now evaluates the independent, rank-two latent
and full-covariance fits in both layouts. The wide example constructs
its mesh input in the row order used by the response formula. A table
shows the status and likelihood for each layout.

## 3a. Decisions and Rejected Alternatives

Keep `trait` and `coords` as the spatial formula markers. The data
columns are `response` and `unit`, and the mesh supplies the
coordinates. Compare total spatial covariance for the rank-two
model with unique variances because its shared and unique
decomposition is ambiguous. Both latent fits report degeneracy,
so the table withholds the latent-model AIC.

## 4. Files Touched

Local R naming commit `870c1414` changes
`vignettes/articles/spatial-models.Rmd`. The parity ledger records
the scoped example and render checks under DOC97.

## 5. Checks Run

Both R runtimes produced the same comparison values. Within
each of the three pairs, all 300 measured unit-response cells,
mesh vertices, projection rows and finite-element matrices
matched exactly. The reported log likelihood, practical range,
total covariance, conditional link predictions, fixed estimates
and observation SD also matched exactly. The saved page passed
the 382-input and 369-HTML-path audit. Its mesh PNG was byte-identical
to the prior figure.

## 6. Tests of the Tests

The comparison joins measured values and predictions by unit and
response, then checks the actual fitted projection against the
mesh. Both layouts agree on the latent fit's degenerate status
and nonpositive Hessian flag. A separate legacy-spelling replay
uses the archived R runtime.

## 7a. Issue Ledger

DOC97 gains a receipt for this article. Remaining site-wide
layout checks and the final builds keep their existing gates.

## 8. Consistency Audit

Rose checked the spatial marker forms, the exact fitted mesh
alignment and the handling of the degenerate pair. The existing
isotropic plot example is preserved. The rendered table omits
the latent AIC and describes the total-covariance comparison.

## 9. What Did Not Go Smoothly

The first canonical long attempt used `response` inside the
spatial term. Pinned R requires the literal `trait` there.
A second run exposed that the location token should be
`coords`. The final clean runs use the documented markers
and the canonical data-column selectors.

## 10. Known Residuals

This evidence does NOT cover spatial recovery, interval
calibration, directional anisotropy or the held plot work.

## 11. Team Learning

Spatial layout equivalence needs a keyed response check and a
projection check. Two formulas can look equivalent while
assigning projection rows to different locations.

## 12. Cross-Product Coverage

Native pinned and naming-build gllvmTMB use the same scope here.
This check does NOT cover new GLLVModels fitting behavior or
the R JuliaCall engine.
