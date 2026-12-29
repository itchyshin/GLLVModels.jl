# Fixed ordinal fits from wide and long data

## 1. Goal

Fit the same fixed ordinal model from both layouts through the
ordinary R and Julia formulas. Keep the fitted cutpoints and
standard errors comparable when some responses are missing.

## 2. Implemented

Julia accepts `responses(...) ~ 1` with `ordinal_probit()` and
`ordinal_logit()`. The selected columns are ordinal responses
with separate intercepts and cutpoints. An unavailable outcome
contributes no likelihood. The paired guide shows which fitted
matrix and labels to supply for a Wald cutpoint table.

## 3a. Decisions and Rejected Alternatives

Dispatch only the intercept-only formula to the existing fixed
ordinal fitter. Preserve the explicit variational route for
wide latent ordinal probit. Keep fitted response order equal
to formula order. The native fit type is the same one that the
long formula returns.

## 4. Files Touched

The ordinary wide dispatch is in `src/r_api.jl`. The test
oracles and native regression are
`tools/r_oracle/ordinal_fixed_wide.{R,jl}` and
`test/auto/test_ordinal_fixed_wide.jl`. The paired guide,
API help, cutpoint reference and README show the new call.

## 5. Checks Run

The archived and response-naming R runs produce identical
tables within each layout. All 128 paired Julia checks passed
across complete and masked data and both links. The complete
models use 600 measured cells and the masked models use 593.
Pinned R's largest layout gap in likelihood was 5.01e-12.
The native suite passed 18 new assertions, and all 122 existing
paired variational checks passed. The copied R and Julia guides
returned the same cutpoint report for their two layouts. The
standalone page rendered and the reader-source audit passed.

## 6. Tests of the Tests

Three responses have two, three and four categories. Their
count of free cutpoints is zero, one and two respectively.
The wide formula reverses the reference response order, and the
long data reverse physical rows. The masked case has both a
missing measurement and a wholly missing unit. Empirical
first-category proportions provide an independent intercept
reference through the inverse link.

## 7a. Issue Ledger

Two new verified cases bring the ledger to 1,327 scoped cases
across 275 of 284 pinned keys. Both deletion controls pass.
Broader ordinal cutpoint coverage remains open under OC5.

## 8. Consistency Audit

Rose checked the fixed branch, category-code checks and
missing-response path. The explicit variational option takes
the same route as before. The fixed models reject offsets,
weights and fitter controls on this quoted route.

## 9. What Did Not Go Smoothly

The first R reader assumed prediction returned a bare numeric
vector. The public call returns a table with unit and response
keys. The oracle now verifies those keys explicitly and reads
the link estimates from its `est` column.

## 10. Known Residuals

This check does NOT cover non-variational latent wide models,
structured ordinal effects, or factor-based category encodings
in Julia.

## 11. Team Learning

Check fixed ordinal fits against empirical link quantiles.
The analytic intercept is the negative link quantile of the
first-category fraction. This detects an incorrect location
anchor even when two formula paths use the same fitter.

## 12. Cross-Product Coverage

The oracle checks native pinned and naming-build gllvmTMB
against the ordinary Julia fit and cutpoint methods. This
does NOT cover changes to the R JuliaCall bridge or DRM.
