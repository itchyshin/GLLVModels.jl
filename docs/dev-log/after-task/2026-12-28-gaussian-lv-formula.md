# Predictor-informed latent scores in Gaussian formulas

## 1. Goal

Use the ordinary Julia fitting and extraction calls for a complete
Gaussian response block with predictor-informed unit scores.

## 2. Implemented

Both layouts accept `latent(..., unique=false, lv=~x)` for the
checked shared-residual model. The fitted design supports numeric
and factor predictors. The ordinary effects report provides
named axis or response estimates and Wald intervals. The score
extractor distinguishes the predictor mean, fitted innovation
and total score.

## 3a. Decisions and Rejected Alternatives

Form the latent predictor contrast matrix before removing its
intercept. Center the design and responses for the Gaussian
likelihood, then restore the original-scale intercept and
predictor mean in the public reports. Fixed-only prediction
returns the response intercept. A fresh known unit reuses
its fitted total score, including when supplied predictors change.

## 4. Files Touched

Formula dispatch, the Gaussian latent predictor fit and reports,
paired oracle scripts, a native regression, shared guide data,
Julia help, the parity guide and fixture-copy list, README and
the evidence ledger.

## 5. Checks Run

The 292 paired checks used the pinned TMB library and corrected
R naming candidate. The 83 native and neighboring checks include
the explicit R confidence-level spelling. Both tutorial layouts
ran in clean R and Julia sessions and the Julia check logged 12
assertions. R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Julia rendered 39 pages and passed 25 navigation targets.
The corrected R naming site's 369-page re-audit passed.

## 6. Tests of the Tests

Shift the covariate so the response mean differs from the
fixed intercept. Use shifted fresh predictors for the same unit
and for an unseen unit. Compare those predictions by unit and
response, independently from the reported mean scores. A factor
covariate tests both the names and numerical effects of treatment
contrasts. Reversing the wide formula order checks the fitted
loading and response tables against R in that order. An
explicit skipped-SE fit preserves point estimates
and marks the Wald cells missing.

## 7a. Issue Ledger

Six scoped cases give 1,044 verified cases on 200 of the 284
pinned keys. Both inventory deletion controls passed.

## 8. Consistency Audit

The two tutorial layouts use the same numeric values and both
teach the preferred response names. The Julia formula delegates
to the existing Gaussian likelihood. The native matrix effects
method retains its original response-effect default.

## 9. What Did Not Go Smoothly

The first pairing passed numeric CSV columns typed as Any to
StatsModels, which treated their values as factor levels. The
formula now recognizes generic numeric columns before applying
its schema. The compound formula test also caught Julia parsing
`~x + group` as an addition outside the unary tilde. Both the
compound spelling and parenthesized design are accepted.
The rendered tutorial initially linked to a CSV still in the
VitePress staging directory. Adding it to the fixture-copy list
and rerunning that finalization step put the exact data at the
linked path. The earlier rendered page sources were unchanged.

## 10. Known Residuals

The paired fits have one latent axis and a shared response
variance. Other ranks, separate response variances, non-Gaussian
formulas, replay and profile or bootstrap effects remain open.
The full Julia package suite is pending.

## 11. Team Learning

The response mean can be used to center the Gaussian likelihood,
but it differs from the original-scale intercept on a shifted
design. Compare the predictor-informed mean score and the
fixed-only predictor independently.

Memory receipt: D-392.
Golden Set: wide and long formulas, numeric and factor designs,
non-centered predictors, fixed and conditional predictions,
known and unseen units, Wald tables and skipped SEs.

## 12. Cross-Product Coverage

Complete single-tier Gaussian fits with per-response intercepts,
rank one, one common variance and both data layouts. The tests
cover numeric and factor predictor admission, signed scores,
the rotation-invariant effects, and available Wald inference.
<!-- check-after-task.R scope marker: does NOT cover -->
