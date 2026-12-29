# Poisson latent predictors in the ordinary Julia fitting workflow

## 1. Goal

Fit and report a Poisson latent predictor through `gllvm` with
both `responses(...)` and long `response` and `unit` selectors.

## 2. Implemented

The complete unweighted rank-one Poisson formula fits shared loadings
and response-specific unit variances by default. Set `unique=false`
to fit the shared loadings alone. The fitted object supports named
effects, Wald intervals, latent scores, covariance, variance shares
and predictions. The guide uses the same data in wide and long form.

## 3a. Decisions and Rejected Alternatives

The Poisson formula uses the existing Laplace likelihood. The
response-specific standard deviations augment the loading factor
for fitting and prediction. The reported scores use the shared axes.
On this new formula route, `predict` defaults to log expected counts
and `fitted` returns expected counts, matching the pinned R calls.
The optional count link residual is computed from fitted means and
kept separate from the variance shares.

## 4. Files Touched

The ordinary formula entry, shared latent formula parser and reports,
Poisson likelihood adapter, pinned R and Julia checks, native tests,
paired guide, CSV fixture, Julia help, README and parity ledger.

## 5. Checks Run

The 564 paired checks passed against pinned R
`217a2e6b3408e050da44018af4387ef4a8a3dc96` and the corrected R
naming candidate. The 292 shared Gaussian and 1,198 default-variance
Gaussian regression checks passed. The 81 focused native checks and
33 ordinary Poisson diagnostics passed.

The Julia base is `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
The wide and long tutorial ran in clean sessions with 14 Julia
assertions. The Julia site rendered 39 pages and passed 25 navigation targets.
The corrected R candidate's existing 369-page site passed its audit.

## 6. Tests of the Tests

The tests omit `unique`, set it explicitly, and request the shared-only
model. They reorder the wide response list and reverse the long rows.
The same tests compare log and response scales, known and unseen units,
and Wald reports with standard errors available or disabled.

## 7a. Issue Ledger

Eight scoped cases bring the ledger to 1,059 cases on 200 of 284
pinned keys. The name inventory passes both deletion controls.

## 8. Consistency Audit

The examples, help and README use ordinary `gllvm` and the new
response names. The optional count link variance stays distinct
from both fitted unit variance components in the covariance report.
The shared parser preserves the two tested Gaussian workflows.

## 9. What Did Not Go Smoothly

Four independently fitted score comparisons exceeded the tolerance
by about 0.000002 while likelihood, prediction and covariance checks
passed. The follow-up compares the returned scores at the exact R
fitted coordinates and matches within 0.0000002. The independent
fit tests still check likelihood, effects, intervals and predictions.

## 10. Known Residuals

The paired Poisson evidence covers complete, unweighted rank-one
fits with one observation per unit and response. Higher ranks,
weights, missing outcomes and refits require their own tests.
The full Julia package suite is pending.

## 11. Team Learning

Use the same fitted loading and variance coordinates to check the
score calculation when independent optimization changes scores
more than predictions. Keep both comparisons.

Memory receipt: D-392.
Golden Set: both layouts, omitted and explicit unique variances,
changed predictors for a known and unseen unit, and separate
link and response predictions.

## 12. Cross-Product Coverage

Complete rank-one Poisson data, one numeric latent predictor,
both layouts, two variance structures, conditional and fixed
predictions, both scales and Wald effect summaries.
<!-- check-after-task.R scope marker: does NOT cover -->
