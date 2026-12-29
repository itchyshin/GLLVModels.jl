# Marginal standard errors for retained latent scores

## 1. Goal

Match the pinned R score uncertainty on ordinary retained Laplace
fits, including measured masks, grouped trials and two latent axes.

## 2. Implemented

`getLV(fit; se = true)` returns the fitted scores with a standard-error
matrix in the same unit and axis order. The calculation adds the
propagated fitted-parameter covariance to each unit's conditional
score covariance. Two scalar coordinates per measured response give
the derivatives with respect to its linear predictor and dispersion.
The outer information comes from the existing fitted-objective adapter.

## 3a. Decisions and Rejected Alternatives

The default `se = false` still returns point scores. A user can request
errors for unrotated scores, as in pinned R. Unusable information
returns fitted point scores with unavailable errors. A dispersion
boundary can have usable information. The calculation uses the
fitted Julia Laplace objective and its recorded curvature choice.

## 4. Files Touched

The uncertainty code sits with the retained fit methods in
`src/r_api_count_missing.jl`. The paired checks are in
`tools/r_oracle/retained_getlv.jl` and
`test/auto/test_retained_latent_scores.jl`. The wide and long
examples in `docs/src/gllvmtmb-parity.md` exercise the explicit option.

## 5. Checks Run

The R pin is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The R package and naming candidate supplied byte-identical reference
files. In the first pinned rank-one Poisson proof, directly inverting
the reported joint precision agrees with the Schur calculation and
public errors within 2.22e-16. A separate likelihood, with an analytic
profile score and its numerical derivative, agrees within 8.89e-8.

Julia passed 867 paired and 30 native checks for the 17 interior
fits, including manual unit order, grouped trials and measured
masks. The largest rank-one error discrepancy was 1.93e-6. The
rank-two NB2 maximum was 5.99e-5. The final admission check preserves
these code paths and was separately exercised on independently
fitted and shared rank-one NB2 boundary coordinates. At the pinned
R coordinates the smallest information eigenvalue is 1.173e-6 in
both engines. The largest score-error difference is 1.93e-7.

The copied R and Julia guide returned 240 keyed errors with a
largest difference of 2.13e-6. The build and reader audit verified
39 Julia pages, 26 routes and 679 input hashes. The existing 369-page
R site matches 382 inputs. The ledger deletion controls passed.
Receipts are in `../gllvm-runtime/retained-getlv-1229/`.

## 6. Tests of the Tests

For the pinned Poisson reference, omitting propagation changes the
reported errors by up to 0.05715. The checks compare the errors
against pinned R with a tolerance much smaller than that gap.
Whole-axis sign changes preserve the errors. Reordering units
reorders both returned matrices. The wholly unmeasured retained
unit has zero score and standard error one.

## 7a. Issue Ledger

TF10 records the scoped retained Laplace uncertainty contract.
The fitting engine, closing-run extractor files and native
point-score defaults retain their existing behavior.

## 8. Consistency Audit

The conditional precision is evaluated at the fitted unit modes.
The fixed covariance belongs to the fitted marginal objective.
The independent review verified the response-specific mixed
derivatives, packing order and shared dispersion accumulation.
The uncertainty report uses the same mask and trial totals as
the point fit.

## 9. What Did Not Go Smoothly

TMB's mutable current coordinate vector moved during `sdreport()`.
The independent proof uses the saved coordinates to reproduce the
conditional block. The first Julia scratch checker selected the
wrong CSV column and called the native conditional helper with an
unsupported keyword. The production comparisons read the pinned
header and use the measured mask for each unit.

## 10. Known Residuals

Paired numerical agreement applies to the checked default-curvature
fits. An explicit alternative Laplace curvature can change the fitted
objective. The comparisons establish pointwise numerical agreement.
The independent Julia NB2 boundary fit has a smallest information
eigenvalue of -8.84e-12 and withholds errors. The pinned R fit reaches
a different boundary point with positive-definite information. The
tests leave statistical coverage, the full package sweep and other
latent structures open.

## 11. Team Learning

Keep the conditional variance, objective used for fixed uncertainty,
and parameter-to-score derivative separate. Matching a fitted mode or
a conditional score SD alone cannot verify the marginal report.

## 12. Cross-Product Coverage

The label `does NOT cover` applies to other score tiers, coverage
calibration, release readiness and DRM.
