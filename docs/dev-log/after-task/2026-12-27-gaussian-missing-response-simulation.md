# Simulate uncertainty for missing Gaussian responses

## 1. Goal

Expose pinned R's fitted missing-response simulation through
ordinary Julia `predict_missing` on Gaussian latent-factor ML fits.

## 2. Implemented

The `:sim` route draws fixed effects, unit scores and loadings from
the selected marginal covariance. Each draw recomputes the loading
times score product. The report gives empirical standard errors and
90% and 95% quantiles for the fitted mean and a new observation.
The default is 2,000 draws. A supplied seed reproduces the R stream
without changing Julia's caller RNG. Omitting the seed gives repeatable
results from the same fit.

## 3a. Decisions and Rejected Alternatives

The covariance select uses the fixed coordinates, score blocks and
loadings that can affect the missing cells. It combines the fitted
parameter covariance and the conditional score covariance. The draw
retains the product of loading and score deviations as well as their
first-order terms. Observation noise follows the fitted report's row
order, including when the source rows are reversed.

## 4. Files Touched

The new report is in `src/r_api.jl`. The paired fixtures live in
`tools/r_oracle/gaussian_missing_sim`. The native regression extends
`test/test_predict_missing_p1.jl`. The README, paired guide and post-fit
reference explain the public route.

## 5. Checks Run

All 132 paired assertions passed. Both R libraries produced identical
fixtures. The exact examples ran in clean R and Julia processes.
The Julia guide ran without R or Rscript on PATH. All 287 neighboring Julia checks passed.

The Julia site rendered 39 pages and verified 25 navigation targets.
The paired guide and post-fit reference include the seed and draw count.
The local R naming candidate passed its 369-page source audit.

R oracle `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The fixtures cover rank-one and rank-two Gaussian models in wide and
shuffled long data. A separate reversed wide table leaves only two
response columns with missing cells. That test checks that unrelated
loading coordinates do not change the assigned stream. The tests also
cover RNG isolation, default repeatability, an explicit draw count,
rank-zero refusal for a nonempty report, and the empty report schema.

## 7a. Issue Ledger

One scoped case extends `predict_missing`. The ledger has 936 cases
across 178 of 284 keys. Both deletion controls passed.

## 8. Consistency Audit

The point estimates and earlier Gaussian uncertainty routes passed
their regressions. The exact example keeps both data layouts.
The local site audit checks the rendered simulation call and its
reference. The full Julia core and package suites remain open.

## 9. What Did Not Go Smoothly

One guide quantile differed by about 1.1e-5 with the default R
optimizer. The R example now requests a tighter tolerance for the
paired comparison. The tolerance on the reported values stayed fixed.

## 10. Known Residuals

Fit-derived default seeds are repeatable within an engine. Independent
fits can differ in the digits used to derive their seeds. Use an
explicit matching seed when checking cross-engine results. The
bootstrap route remains open.

## 11. Team Learning

Check the selected fitted covariance before attributing differences in
a seeded report to the random generator. Match residual draws to
the requested report order separately from the latent factor order.

Memory receipt: D-392 and the ordinary Julia workflow decision.
Golden Set: two latent ranks, both layouts, reversed wide rows with two
affected responses, and the empty and rank-zero cases.

## 12. Cross-Product Coverage

The evidence covers the fitted Gaussian simulation report with ordinary
loadings only.

`does NOT cover`

Parametric bootstrap, non-Gaussian missing response fits or calibrated
interval coverage.
