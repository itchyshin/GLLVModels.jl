# Gaussian fitted reports and model comparison

## 1. Goal

Run fixed-effect reporting, fitted summaries and likelihood-ratio
comparisons from the public Gaussian formula fit. Preserve the existing
explicit-data calls and the concise summary on a native Gaussian fit.

## 2. Implemented

The quoted wide fit supports `tidy(fit)`, `summary(fit)` and
`anova(fit1, fit2)`. The long fit also supports reporting when it retains
its data. Use `summary(fit; report = true)` for a structured summary
on a core Gaussian fit. Its ordinary compact text stays the default.

`anova` checks the fitted response labels, unit IDs, measured values,
observation mask, offsets and integration engine. It checks that the
fixed-effect design is nested before interpreting a fixed-effect step.
The default chi-bar-square result for a single added latent axis is an
approximation. A first latent term or a compound change has no p-value.

## 3a. Decisions and Rejected Alternatives

Use the existing native report and comparison tables. This keeps their
field names, notes and explicit-data callers. Rank-zero comparisons
retain rank zero in the Julia table. The pinned R table can display 1
for the no-latent fit, but it also withholds a p-value when the first
latent term is added. Both engines report the likelihood ratio.

## 4. Files Touched

Public methods and fitted-data checks are in `src/r_api.jl`.
Long Gaussian fits save comparison labels in `src/formula.jl`.
The compact summary accepts the report option in `src/postfit.jl`.
The README, API, post-fit reference and parity guide show the public
calls. The matched fixtures and ledgers record the checked routes.

## 5. Checks Run

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The native reporting regressions passed 794 assertions, the native
model comparison fixture passed 79, and the guard and display suite
passed 22. The 97 focused reporting, model comparison, mixture and display
checks passed. The paired checks used the exact pinned R fit for numeric
comparisons and ran the clean-session tutorial on the R naming candidate.
Six reported numbers agreed within 7.41e-6 across the rendered guide
examples. The ledger passed both deletion controls.

## 6. Tests of the Tests

The comparison refuses same-sized fits with changed responses or unit
labels. It refuses different observed-cell masks even when the count is
the same, and refuses non-nested fixed-effect designs. It distinguishes
an added fixed effect, a positive-rank step and a compound change.
A separate R reference pins the refusal to test the first latent term. The report checks include a missing-response fit and
verify that the previous explicit-data summary still agrees.

## 7a. Issue Ledger

The full parity goal remains open at 249 scoped cases across 51 of
284 pinned entries. This checkpoint records separately
the public reports, direct likelihood-ratio comparisons, retained row
checks, and default and explicit comparison rules.

## 8. Consistency Audit

On the complete Gaussian reporting fixture the largest difference in
the checked fixed-effect standard errors was 5.11e-8. The largest
difference among the checked 90% Wald endpoints was 7.42e-6. The
rank-step likelihood ratio and its chi-bar p-value agreed, including
the matched masked-data variant.

## 9. What Did Not Go Smoothly

The pinned R rank-zero to rank-one call keeps the likelihood ratio
and refuses a p-value. The native Julia rank-step rule would treat
that change as an ordinary increment. The public wrapper withholds
the p-value if that transition is supplied. The ordinary Julia fit
currently refuses rank zero, so a full paired fit remains open.

The strict build copied the preceding wording about rank zero into
its generated Markdown. The final local VitePress render refreshed
that paragraph from the source. The reader checks passed 39 pages,
25 navigation targets and the rendered rank-zero boundary. Eight
source file hashes were verified.

## 10. Known Residuals

The checked public route covers ordinary Gaussian ML with a
loadings-only latent tier. Penalized fits, fixed coefficient releases,
other family and covariance combinations, exact R table layout and the
printed fitted-object report remain separate parity items. Both R
libraries passed the rank-zero reference with a shared residual scale,
including the masked shared-slope fit. The Julia fitter still needs
that route.

## 11. Team Learning

Before applying a likelihood-ratio reference distribution, check both
the fitted rows and which model terms are active. Equal observation
counts and a one-unit increment in rank cannot establish either.

Memory receipt: D-392. Golden Set: retained Gaussian reports with
complete and masked observations, one regular fixed-effect step, one
positive-rank step, first latent term, and comparability refusals.

## 12. Cross-Product Coverage

The paired Gaussian fixtures check the fitted report components
and the stated likelihood-ratio comparisons.

`does NOT cover`

Other fitted classes, alternative covariance terms, printed fitted
objects, or the full R–Julia inventory.
