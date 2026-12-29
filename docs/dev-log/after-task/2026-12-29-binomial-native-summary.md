# Native R-style summary for retained binomial fits

## 1. Goal

Compare ordinary Julia binomial summaries with native R on the same
wide and stacked responses. Include grouped trial totals, missing
cells, rank zero, and a report with standard errors skipped.

## 2. Implemented

Use `summary(fit; rule = :gllvmtmb)` after fitting an ordinary
logit Laplace model with `keep_data = true`. The report includes
logit intercepts and their Wald standard errors, between-unit
covariance, communality and missing-response counts.

## 3a. Decisions and Rejected Alternatives

The method shares report assembly with the retained Poisson summary.
Binomial Wald inference uses the fitted trial matrix. Communality adds
the logistic link residual variance `π² / 3` to the denominator.
The report counts measured cells independently of their trial totals.

## 4. Files Touched

The report method is in `src/r_api_count_missing.jl`. The reference
and worked formulas are in `docs/src/`. The paired scripts are
`tools/r_oracle/binomial_native_summary.{R,jl}`.

## 5. Checks Run

Both R builds returned all 24 requested reports. The grouped
include and drop cases each have 353 measured cells and 2,118
trials. The complete subset has 345 measured cells and 2,070
trials. The Bernoulli case has 355 measured cells and 355 trials.
All 591 paired checks, 454 Poisson summary checks and 227 binomial
training-frame checks passed. The copied Julia guide ran and rendered
locally. Documenter resolved the shared summary method.

## 6. Tests of the Tests

The rank-zero test independently computes the log odds and Wald
standard errors from the observed success and failure totals. The
rank-one test verifies covariance axes and the distinct communality
denominator. The grouped pair and total-minus-success formula use
the same retained trial counts.

## 7a. Issue Ledger

GA7 gains coverage for retained logit binomial reports. The two
native R builds also reproduce the recorded wide drop count
difference from Poisson.

## 8. Consistency Audit

The report uses named response coordinates from the retained
design. The two layouts can use different response orders
and the examples compare the same response by label. Rose checked
the Wald trial-matrix argument, the residual variance and the
missing-data scope against the native R references.

## 9. What Did Not Go Smoothly

Both R wide drop reports give 353 total cells and zero dropped
after filtering. Their long counterparts give 360 original
cells and seven drops. Julia reports the original grid and counts
seven drops in both layouts. The measured counts agree.

The first R export padded missing standard errors with spaces.
The export now writes the missing marker without padding. The
rank-zero Bernoulli check also found that the native finite-difference
Wald standard errors differ from analytic curvature by up to
`2.6e-7`. The analytic check uses a `5e-7` bound at the fitted
coefficient for that case.

## 10. Known Residuals

This evidence does NOT cover binomial VA, AGHQ, weighted or
penalized models, structured covariance or the native R printed
layout.

## 11. Team Learning

In a grouped binomial oracle, check the sum of trial totals as well
as the number of likelihood rows. A report can match its measured
cell count while computing the Wald information from the wrong
trials.

## 12. Cross-Product Coverage

The reference is native R gllvmTMB at
`217a2e6b3408e050da44018af4387ef4a8a3dc96` and the parallel
response-naming build at `870c1414`. It does NOT cover JuliaCall
or DRM.
