# Gaussian residual split and communality from long data

## 1. Goal

Read the two variance reports directly after fitting the same
Gaussian unit-diagonal model from wide or long data.

## 2. Implemented

A retained complete long Gaussian fit now supplies the response
names to `extract_residual_split` and `extract_communality`.
The guide shows the long formula and the same post-fit calls in
both packages.

## 3a. Decisions and Rejected Alternatives

The fitted independent diagonal belongs to the unit covariance.
It contributes to the communality denominator. The residual
split describes the implicit distribution variance and a genuine
observation-level diagonal, so its two components are zero here.
The small fixed observation SD used while fitting is outside
that report.

## 4. Files Touched

Julia dispatch and the shared point calculation are in
`src/r_api_re_sd.jl` and `src/r_api_derived_reports.jl`.
The guide is in `docs/src/gllvmtmb-parity.md`. The focused
checks are in `tools/r_oracle/gaussian_variance_layouts.jl`.
Exact guide snippets and outputs are in
`../gllvm-runtime/gaussian-variance-reader-layouts-1230/`.

## 5. Checks Run

The pinned R and naming builds replayed both numerical tables
byte for byte. R's largest wide-to-long communality difference
is 1.48e-11 on the four-response fixture. The three guide
anchors and the link to the long fit passed the standalone
render check. All 24 focused and 46 neighboring Julia assertions
passed, including grouped Gaussian repeatability and grouped
Beta communalities.

## 6. Tests of the Tests

The residual fixture uses a different wide response order from
the sorted long order. The communality check reconstructs the
ratio from the reported shared and total covariance diagonals,
including the fitted independent diagonal. A separate rank-zero
request checks the existing Julia fitting refusal.

## 7a. Issue Ledger

This adds two scoped cases under existing inventory keys and
contributes examples to DOC97. The nine assigned API keys remain open.

## 8. Consistency Audit

The long report calls the retained fit's existing covariance
extractor. The ordinary wide, grouped Gaussian and grouped Beta
communality reports use the same point calculation as before.

## 9. What Did Not Go Smoothly

The R reference returns no communality for a rank-zero model
even though its residual split remains defined. The existing Julia
long `pervar` fitter refuses rank zero before reporting. The guide
states the fitting requirement.

## 10. Known Residuals

The full local integration checks remain pending on the final
revision.

## 11. Team Learning

Check which diagonal enters each report. A single Gaussian fit
can have a positive independent unit variance and zero reported
observation-level variance.

## 12. Cross-Product Coverage

This checks complete long Gaussian fits with an independent unit
diagonal. It does NOT cover incomplete response grids, repeated
occasions, rank-zero fitting or confidence intervals for long-fit
communality.
