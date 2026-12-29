# Poisson examples through the ordinary Julia fitter

## 1. Goal

Move three Poisson examples to `gllvm` after checking the replacement
against the legacy Julia matrix fitter.

## 2. Implemented

The interface tour, community abundance vignette and confidence-interval
guide now use the intercept-only formula and an empty covariate table.
The migration inventory records the explicit shared-dispersion NB2 call.

## 3a. Decisions and Rejected Alternatives

Keep the matrix fitter for existing callers and for controls outside the
checked formulas. Both fitted routes use the same Poisson likelihood on
these examples. The NB2 formula and matrix defaults specify different
dispersion models, so the migration note gives the explicit setting.

## 4. Files Touched

- `docs/src/tutorial.md`
- `docs/src/vignettes/community-abundance.md`
- `docs/src/confidence-intervals.md`
- The local design inventory, check log, phase snapshot and gate ledger.

## 5. Checks Run

The Poisson matrix and formula fits passed 31 checks for unweighted,
weighted and masked counts. The three exact fit snippets passed 12
checks on the community example's two-axis data. The NB2 case passed 11
checks. Its shared model has log likelihood -767.6570131 and the ordinary
formula default with one dispersion per response gives -763.3935169.
Julia 1.13.5 ran with one Julia and one BLAS thread.

The local Documenter build returned zero with deployment disabled.
The reader audit passed 39 pages and 26 navigation links. All three
rendered examples contain the new fit call. The previous grouping
guide, API link and downloadable data still pass their checks.
All 679 recorded Julia site input hashes verified. Use the logs in
`../gllvm-runtime/merged-poisson-verdict-1229/` to repeat these checks.

The 382 current R inputs match the local 369-page R site. The pinned
inventory and both deletion controls passed. There are 1,229 cases
covering 273 of 284 keys.

## 6. Tests of the Tests

The NB2 control omits the dispersion keyword and fits the per-response
model. Passing `disp_group = nothing` recovers the matrix fit's exact
likelihood, size, coefficients, covariance and predictions. A separate
Poisson control preserves the refusal of the matrix-first formula call.

## 7a. Issue Ledger

Partial evidence for G5. The supported matrix calls remain available.
Specialized fit arguments and remaining migration checks stay open.

## 8. Consistency Audit

Checked the three changed fit snippets as read from the source pages.
The replacement keeps the fit type and fitted outputs used by the
existing post-fit examples. The public package exports `@formula`.

## 9. What Did Not Go Smoothly

The first scratch check tried to read a mask field from the fitted
Poisson object. The corrected check passes the mask to the post-fit
calls as the public API requires.

## 10. Known Residuals

The full Julia suite and the remaining API inventory cases still need
verification on the final candidate.

## 11. Team Learning

Check the default on both sides of a migration before describing the
spelling change. A family name and rank alone leave dispersion
ambiguous on this NB2 route. The lane preflight, D-392 and the
ReproGraph evidence rules guided the work.

## 12. Cross-Product Coverage

This checkpoint covers the ordinary formula replacements stated here.
It does NOT cover generic forwarding from all matrix fitters, paired
NB2 performance, or interval calibration.
