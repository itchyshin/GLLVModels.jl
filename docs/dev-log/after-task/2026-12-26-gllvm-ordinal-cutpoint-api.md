# Ordinal probit and cutpoint tables

## 1. Goal

Expose the R ordinal-probit spelling through ordinary Julia fitting
and add a cutpoint table that can be compared directly with pinned R.

## 2. Implemented

The Julia constructor `ordinal_probit()` pins the probit link and
uses the existing per-response ordinal fitter. `extract_cutpoints(fit)`
keeps its native matrix and category counts. The opt-in table
reports the free cutpoints and can use either the new response label
or the exact legacy R column name. With the fitted data, the table
uses the existing Wald calculation after verifying that the inputs
reproduce the fitted likelihood.

## 3a. Decisions and Rejected Alternatives

The table uses `response` by default. Ask for `format = :r` to get
the column name `trait`. Supply response names in fitted row order.
Julia labels unidentified row names by index if names are omitted.
With the response matrix omitted, the point table gives missing
standard errors and an informational note. `quiet = true` suppresses
the note.

## 4. Files Touched

The constructor and dispatch touch the public API, ordinal family,
formula fitter and structured rank selector. The table uses the
existing ordinal extractors and Wald machinery. The parity guide
now includes paired ordinal examples. The family and extractor
reference pages document the new options.

## 5. Checks Run

Pinned gllvmTMB is
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. The matched ordinal
bundles passed 45 rank-zero probit, 36 rank-zero logit, 30 latent
probit and 15 shared-covariate and routing assertions. The native
logit and ordinal AGHQ suites passed another 55 checks. Both exact
guide blocks ran and rendered from clean sessions. The inventory
passed both deletion controls. Ten further checks compared the
existing Julia exponential and zero-truncated Poisson markers with
the pinned and candidate R rank-zero fits. The strict Julia site
matched 11 recorded source hashes and passed checks on 39 rendered
pages and 25 navigation targets. The guide heading, cutpoint help and
constructor reference were checked in the rendered HTML.

## 6. Tests of the Tests

The mixed-category fixture includes a binary response, which has
no free cutpoint. Tests check the native copy, label order and
standard errors, missing standard errors without calculation data
and suppression of the related note. The reported Wald result
rejects a same-sized response matrix whose altered measurements
change the fitted likelihood.

## 7a. Issue Ledger

The full parity goal remains active, with 210 scoped cases across
41 of 284 pinned entries and 243 entries without a scoped case.
The existing constructor and
fit contracts are checked separately from the results table, and
the initial scope for structured rank selection is Julia forwarding
only.

## 8. Consistency Audit

The paired guide cutpoints and Wald standard errors agree within
3.64e-6 and 4.53e-7, respectively. The complete and masked rank-one
comparisons retain the fitted observation basis. The structured
rank-selector smoke check matches the existing explicit-probit
call. Julia still selects logit by default for `Ordinal()`. The
matched rank-zero exponential and zero-truncated Poisson coefficients
agree with R within 5.44e-8 and 9.78e-10, respectively. Both fixtures
reject a measured zero.

## 9. What Did Not Go Smoothly

The first input-identity test found that the existing ordinal
confidence helper accepts a response matrix with changed values.
The new table checks the reconstructed objective before computing
standard errors. This uses the same Wald calculation at the fitted
parameter values.

## 10. Known Residuals

The new table covers per-response Laplace fits. Shared-cutpoint
fits, ordinal AGHQ fit reports and structured-rank result objects
have separate output contracts. R's empty cutpoint result on
nonordinal fitted classes still needs a Julia parity check. The
full-inventory site and regression gates remain open.

## 11. Team Learning

When an accessor needs the data again, test a valid-looking matrix
with changed values. Dimension checks alone cannot establish that
the matrix was used by the fit. The recovered likelihood is a
check of the underlying model calculation.

Memory receipt: D-392. Golden Set: rank-zero logit and probit,
complete and masked rank-one probit, shared covariates, numeric
versus named response labels, and wrong fitted input refusal.

## 12. Cross-Product Coverage

The paired table tests cover the stated per-response Laplace
fixtures, including binary-only output in Julia.

`does NOT cover`

AGHQ or structured-rank reporting, nonordinal fitted objects,
or all covariance structures.
