# Exact conditional residuals for retained binomial counts

## 1. Goal

Return conditional randomized-quantile residuals and Q–Q plots for
grouped binomial counts fit through ordinary wide and long formulas.

## 2. Implemented

The retained grouped binomial wrapper uses the observed successes,
per-cell trial total and fitted conditional probability. It selects
response rows before taking draws and masks retained unmeasured cells.
The Q–Q report reuses the residual table and labels the fit Binomial.

## 3a. Decisions and Rejected Alternatives

An explicit `type = :randomized_quantile` selects the new report.
The native matrix defaults and explicit Pearson and simulation-rank
calls keep their existing paths. The separate native mask work
under PR #2194 retains its owner.

## 4. Files Touched

The retained method and Q–Q dispatch are in `src/r_api_count_missing.jl`.
The paired scripts are `tools/r_oracle/retained_binomial_exact_rq.R`
and its Julia counterpart. The public guide shows both layouts.
The focused package exercise is `test/auto/test_retained_binomial_exact_rq.jl`.

## 5. Checks Run

Pinned gllvmTMB at `217a2e6b3408e050da44018af4387ef4a8a3dc96` and
the R response-naming candidate returned twelve identical tables.
Four logit fits passed 232 paired checks. Both layouts had 353
measured outcomes. Include returned 360 rows. Drop returned 353.
The largest paired CDF, draw or residual gap was 8.70e-7.
The 16 native, 11 retained prediction SE, 24 README and 33 Poisson
report checks passed.
Both clean guide examples and the standalone render passed.
The guide’s largest numerical gap was 5.37e-6 across 240 rows.

## 6. Tests of the Tests

The fixture varies trial totals and contains a wholly unmeasured
unit. Independent binomial CDF calculations check both bounds at
the fitted probabilities. The seed test checks the next caller
draw, and the figure test compares both coordinates of actual
ggplot points with the Julia panels.

## 7a. Issue Ledger

Two cases bring the ledger to 1,368 scoped cases across 275 keys.
The existing nine owner assignments still apply. BE7 records the
verified wrapper and BE6 remains open for the native residual work.

## 8. Consistency Audit

The conditional report follows the fit’s recorded row order in each
layout. Fitted probabilities and trial totals are aligned by unit
and response. Both engines omit the same seven retained unmeasured
cells from the residual samples. The local audit accepts the checked
wrapper scope. The final integrated run remains open.

## 9. What Did Not Go Smoothly

An earlier scratch fixture had five masked cells. The expected
measured-count check rejected it before the CDF comparison.
The paired run uses the established seven-cell fixture.

## 10. Known Residuals

This report does NOT cover the native matrix mask change, likelihood
weights, non-logit paired fits, or the final integrated package run.

## 11. Team Learning

Check binomial residuals with different trial totals within a single
response. Good agreement on the fitted probabilities can coexist with
a residual report that uses the wrong count distribution.

## 12. Cross-Product Coverage

Pinned native R and the naming candidate provide the four logit
reference fits. Julia uses the ordinary public retained methods.
This report does NOT cover the R JuliaCall residual adapter.
