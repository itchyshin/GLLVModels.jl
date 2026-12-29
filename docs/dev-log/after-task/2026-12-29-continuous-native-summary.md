# Native R-style summaries for retained Beta and Gamma fits

## 1. Goal

Compare ordinary retained Beta and Gamma Laplace summaries with native
R in wide and stacked formats. Exercise rank one, rank zero, both
missing-response policies and reports without standard errors.

## 2. Implemented

The retained Beta and Gamma fits accept
`summary(fit; rule = :gllvmtmb)`. The report uses the fitted
fixed-effect table, between-unit covariance, communality and the
recorded missing-response counts.

## 3a. Decisions and Rejected Alternatives

Between-unit covariance is the fitted loading product. Gamma communality
uses the trigamma of the fitted group shape in its denominator.
To match native R's fit, the Julia examples estimate separate shapes
with `disp_group = :response`.

Beta communality uses two trigamma terms from each response's fitted
precision and mean conditional probability. Include takes that mean
over the retained model rows. Drop uses the measured rows.

## 4. Files Touched

The report is in `src/r_api_count_missing.jl`. The two-layout examples
and shared API reference are under `docs/src/`. The paired checks are
in `tools/r_oracle/continuous_native_summary.{R,jl}`. They use the
downloadable Beta proportions and the exact Gamma input from the
existing bridge fixture.

## 5. Checks Run

Both R builds returned all 40 requested reports. The masked Beta fit
uses 293 of 300 cells and the masked Gamma fit uses 394 of 400.
Each fixture drops a fully unmeasured unit and two other measurements.
Julia passed 984 paired checks and all 454 Poisson summary regressions.
Both copied examples ran, the standalone guide rendered and Documenter
resolved the shared summary method. The ledger now records 1,334
verified cases across 275 of 284 names.

## 6. Tests of the Tests

The R oracle derives communality from the fitted covariance and each
response's shape or precision. For Beta it first averages the
conditional probabilities on the relevant model frame. The tests
check both covariance axes, the reported coordinates and the
estimated dispersion separately.

## 7a. Issue Ledger

GA7 gains native Beta and Gamma report coverage. The separate R
JuliaCall Gamma admission rule has its own open ledger item.

## 8. Consistency Audit

The report takes curvature from the existing joint Wald routine and
selects the fixed block. The Julia examples specify the same Gamma
dispersion grouping as native R. Rose checked the Beta conditioning
rule against the pinned model frame and verified the output labels.

## 9. What Did Not Go Smoothly

Both native R wide drop reports count the filtered grid as the total
and show zero drops. Julia counts the original grid in both layouts,
including the measurements that the fit excludes.

## 10. Known Residuals

This evidence does NOT cover variational or quadrature fits,
structured covariance, penalized fits, or the native R printed layout.

## 11. Team Learning

For a Beta summary, control which rows train the response mean independently
of which rows enter the likelihood. A fitted covariance agreement cannot
establish the same communality denominator.

## 12. Cross-Product Coverage

The reference is ordinary native gllvmTMB at
`217a2e6b3408e050da44018af4387ef4a8a3dc96` and the response-naming
candidate at `870c1414`. This evidence does NOT cover JuliaCall or DRM.
