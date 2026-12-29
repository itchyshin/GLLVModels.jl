# Native R-style summary for retained Poisson fits

## 1. Goal

Compare the ordinary Julia summary against native R on the same
Poisson Laplace fits. Exercise the fitted fixed effects, covariance,
communality and availability of standard errors.

## 2. Implemented

The retained wide and stacked Julia fits accept
`summary(fit; rule = :gllvmtmb)`. The report gives the fixed-effect
table, latent covariance and communality, and counts the measured
and missing cells. Use `se = false` to skip calculating Wald standard
errors for the report.

## 3a. Decisions and Rejected Alternatives

The covariance table uses the fitted loading product. Communality
adds the Poisson link residual to the denominator. The fitted
conditional means for that residual come from the model frame
selected by the missing-response policy. The R JuliaCall report
uses its own covariance estimand. The bare Julia summary keeps its
existing behavior.

## 4. Files Touched

The summary method is in `src/r_api_count_missing.jl`. The README
points to the worked formulas in `docs/src/postfit-tables.md` and the
API reference lists the method. The paired tests live in
`tools/r_oracle/poisson_native_summary.{R,jl}`. They reuse the
400-cell fixture from `tools/r_oracle/poisson_checkpoint.jl`.

## 5. Checks Run

Both installed R builds ran the complete, response-include,
response-drop, skipped-SE and rank-zero cases in both layouts.
The oracle checks the installed library path, the fit verdict
and the report. Julia passed 454 paired checks. The copied guide
formulas agree in both layouts, and Documenter resolves the new
summary method. The existing predictive plot suite passed all 484
checks with its recorded fixture. The pinned R source and installed shared library
passed the frozen pin checks. The ledger has 1,330 scoped cases
across 275 of 284 names.

## 6. Tests of the Tests

The R oracle recomputes each communality from the fitted covariance
and the conditional fitted counts. It checks covariance axes, fixed
effects and observed counts separately. The missing fixture includes
three missing cells and all four responses from one unit, so a
measurement count cannot stand in for the size of the unit grid.

## 7a. Issue Ledger

GA7 gains checked ordinary Poisson coverage. Other family and
model classes remain open. The report count difference on the R
wide drop route is recorded alongside the comparison.

## 8. Consistency Audit

The Julia rule requires ordinary unweighted log-link Laplace
fits with separate response intercepts. The existing bridge
report and the compact Julia summary use their established
dispatch. The fit code stays separate from the report.

## 9. What Did Not Go Smoothly

Both pinned R builds count 393 model cells on the wide drop route.
They record that filtered number as the total and report zero drops.
The long route counts 400 original cells and seven drops. Both
routes fit 393 measured responses. Julia's retained summary reports
400 original cells and seven drops in both layouts.

The first predictive-regression command used the unpermuted input.
It failed the same 60 checks with and without the summary change.
The R reference matches all 119 measured positions in the recorded
permuted fixture and 17 positions in the unpermuted one. The replay
with the correct input passed.

## 10. Known Residuals

This evidence does NOT cover weighted, variational, AGHQ or
predictor-informed Poisson reports, nor the native R printed layout.

## 11. Team Learning

Compare the received model frame to the original input before
matching missing-data counts. Here the same numerical fit leaves
different metadata in the two R layouts.

## 12. Cross-Product Coverage

The native R oracle uses gllvmTMB at
`217a2e6b3408e050da44018af4387ef4a8a3dc96` and the response-naming
build at `870c1414`. It does NOT cover a JuliaCall fixture or DRM.
