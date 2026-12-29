# Empty cutpoint reports for retained nonordinal fits

## 1. Goal

Verify the ordinary explicit R-format cutpoint table for retained
Binomial, NB1, NB2, Beta and Gamma fits.

## 2. Implemented

The ordinary Julia extractor accepts `format = :r` on those retained
fits and returns the five typed empty columns used by R. The default
Julia method boundary is unchanged. Both quiet settings produce the
same table without messages.

## 3a. Decisions and Rejected Alternatives

The retained response wrapper identifies the fitted nonordinal
families. The report uses that type and requires no covariance
calculation. The existing Gaussian prior and Poisson likelihood-weight
checks apply before constructing the table.

## 4. Files Touched

The explicit report is in `src/r_api_fit_display.jl`. The fitted
cross-language checks are in `tools/r_oracle/retained_nonordinal_cutpoints.{R,jl}`,
with a package regression in `test/auto/test_retained_nonordinal_cutpoints.jl`.
The worked formulas are in `docs/src/postfit-extractors.md`.

## 5. Checks Run

Both R runtimes return 15 identical fitted reference records. The
ordinary rank-zero and rank-one fits include wide and long layouts,
with the two response policies represented. R returns the typed
empty table even when covariance computation is skipped. The
grouped Binomial fits measure 353 cells, and the other fixtures
measure 355. The residual degrees of freedom follow the corresponding
fitted parameter counts. The separate retained fit with a positive
loading-only ridge also returns the empty table in both engines.
All 196 paired and five package checks passed. The paired Bernoulli
example ran and rendered.

## 6. Tests of the Tests

The check verifies every field's name, element type and length.
It confirms that the fitted references contain no TMB covariance.
It separately compares measured counts, fitted design rows and
residual degrees of freedom, including grouped trials.

## 7a. Issue Ledger

OC5 gains six retained nonordinal family and response-encoding cases.
TD3 gains the measured-design and residual-count comparison on the
same ordinary fits.

## 8. Consistency Audit

The fitted wrapper admits ordinary retained families. The comparison
uses an explicit per-response dispersion for Julia Gamma to match
the checked R models.

## 9. What Did Not Go Smoothly

The first review identified a loading-only penalty admitted by the
Binomial formula. A separate pinned fit was necessary to determine
whether that empty report is available under the ridge. Both engines
returned it after verifying that the penalty was active.

## 10. Known Residuals

The checked extension covers retained nonordinal fits. The ordinary
Beta and Gamma covariance and dispersion estimates are outside the
cutpoint table.

## 11. Team Learning

An empty report can still carry an admission rule. Exercise it on
an actual fit with covariance skipped before deciding that the
fitted class or standard error settings are irrelevant.

## 12. Cross-Product Coverage

Native R/TMB is pinned to `217a2e6b3408e050da44018af4387ef4a8a3dc96`
and naming to `870c1414`. It does NOT cover R JuliaCall, variational
fits or uncertain cutpoints of ordinal models.
