# Retained Beta training design

## 1. Goal

Expose the measured training frame, fixed-effect matrix and fitted
terms from ordinary wide and long Beta fits.

## 2. Implemented

Passing `keep_data = true` reuses the retained response record and
keeps the existing per-response Beta precision default. Prediction,
residuals and inference use the stored mask. The explicit bridge rule
gives the training-data refusal already verified on Beta JuliaCall.

## 3a. Decisions and Rejected Alternatives

The public fitter still estimates the Beta model using the existing
grouped likelihood. A masked cell uses a finite internal placeholder
with its mask set to false. Training accessors read the measured cells
from the original data, preserving the fitted response labels.

## 4. Files Touched

The quoted and long formula paths use the retained response API.
The paired scalar oracles, guide, API help and parity ledger record
the added Beta case.

## 5. Checks Run

Pinned and response-naming R returned 32 identical files across six
fits. Each frame has 355 measured proportions, including the same
original data keys in both layouts. R and Julia checks cover the
measured fixed design, fitted terms, rank zero and one, and the
include and drop policies at rank zero. All 238 Julia checks passed.
Both copied guide snippets ran and rendered. Their likelihoods agreed
within 7.18e-11. The source reader check also passed.

## 6. Tests of the Tests

The fixture shuffles units and reverses the wide response columns.
It permutes the long table independently and removes all measurements
for one unit. Score comparisons map through fitted unit labels.
The rank residual check uses the report's measured-cell mask.

## 7a. Issue Ledger

TF3 gains the ordinary retained Beta case. Broader training replay
and the other native fit classes remain open. The coverage ledger has
1,317 verified cases across 275 of 284 API keys.

## 8. Consistency Audit

Rose reviewed the retained Beta dispatch and fitted mask. The Beta branch shares the grouped fitted mean, simulation kernel
and inference path. The score check uses the same fitted precision.
The clean Julia example additionally admits explicit logit and tests
the retained formula's refusal of a log link.

## 9. What Did Not Go Smoothly

The first test treated a rank-zero latent tier as an empty accessor
matrix and compared wide scores in input order. It now checks the
absent tier and aligns fitted labels before comparing scores.

## 10. Known Residuals

The retained Beta object keeps the training data needed for its
accessors. Use ordinary `gllvm` to fit again.

## 11. Team Learning

A shuffled wide fixture checks two distinct orders. The frame uses
input order, and the named score report uses fitted factor order.
Compare each according to the keys it exposes.

## 12. Cross-Product Coverage

The checks cover unweighted response-intercept Beta fits with
grouped precision. The scope label `does NOT cover` applies to Beta
covariate formulas, nondefault links, and replay through `update`.
