# Integrated-source models through ordinary gllvm

## 1. Goal

Fit the checked integrated count and detection model through the
ordinary Julia entry point on the same rows as pinned R.

## 2. Implemented

`gllvm` accepts the existing `isdm_sources` declaration with its
quoted long formula. It uses `response` and `unit` as the default
label columns and passes the formula and selected columns to the
existing integrated-source fitter. The guide includes one known-unit
conditional prediction and an explicit fixed-effects prediction for
each of six keyed rows.

## 3a. Decisions and Rejected Alternatives

The ordinary route uses the existing Laplace fitter, source-specific
observation basis and policy for dropping unmeasured rows. The
specialized Julia call retains its original column defaults. The fit
keeps Julia's source declaration order. The paired coefficient
comparison matches labels before comparing values.

## 4. Files Touched

The entry point is in `src/r_api.jl`. The native checks are in
`test/test_isdm.jl`. Paired fixtures are in
`tools/r_oracle/public_isdm.R` and `.jl`. The README, function
reference and parity guide point to the ordinary call. The guide
ships the synthetic CSV read by both tutorials.

## 5. Checks Run

The pinned R and naming candidate runs produced eight byte-identical
files. The ordinary and specialized Julia fits agreed exactly on the
design, loadings, estimates, modes and likelihood. All 70 paired and
544 native assertions passed. The larger likelihood gap against R was
5.11e-9. The largest prediction gap was 2.02e-5 on the response scale.

Both clean tutorial sessions passed and their pages rendered.
Conditional and fixed-only link predictions on six keyed rows matched
with a maximum gap of 4.78e-6. The local Julia site passed 55 source hashes, 39 pages and 25 navigation targets. The rendered guide, help, downloadable data and existing R constructor references also passed.

The R pin is `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main is `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The mixed-source fixture gives a visible difference between conditional
and fixed-only prediction on the same rows. It checks the unseen-unit
fallback separately. The source covariates are tested for exact zeros
off-source. The dropped fit has three separate missing observations,
and all 177 retained labels and predictions are compared.

## 7a. Issue Ledger

Four new cases bring the ledger to 835 scoped cases across 145 of
284 entries. Another 139 entries have no scoped case. Both inventory
deletion controls passed.

## 8. Consistency Audit

The ordinary and specialized Julia routes preserve the same fit class
and methods. The paired guide gives the explicit R and Julia ways to
drop the fitted unit effect. The default unique variance on the four-response model, wide Gaussian
and family spelling regressions passed after adding the long integrated-source branch.

## 9. What Did Not Go Smoothly

The first tutorial comparison treated the displayed row IDs as
strings. Julia's table writer printed an integral ID as `128.0`
where the R writer printed `128`. The check now compares exact
integral row values before comparing predictions.

## 10. Known Residuals

The positional Julia `isdm_source` alias is on the separate
`codex/w24a-isdm-sources-parity-1226` ref. This candidate uses the tested
observation keyword. Prediction uncertainty and the complete package
and final two-site checks remain open.

## 11. Team Learning

Use identical row labels and source-masked columns to compare the
fits. An agreement in likelihood cannot detect a reporting-order
difference, and a prediction comparison can be wrong if it mixes
conditional and fixed-only quantities.

Memory receipt: D-392, the routed GLLVM manifest, the integrated
diagnostic handoff and the pinned source formula probe. Golden Set:
canonical and legacy labels, source order, dropped rows, withheld
units and source-specific links.

## 12. Cross-Product Coverage

The complete and response-drop integrated Poisson and Bernoulli
Laplace point fits are verified on the named source design.

`does NOT cover`

Prediction standard errors, an all-count weighted fit or the separate
ext_isdm route.
