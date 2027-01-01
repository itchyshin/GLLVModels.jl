# After Task | Masked grouped-binomial ranks

## 1. Goal

Use the structured rank selector for incomplete grouped-binomial
responses with measured trial denominators.

## 2. Implemented

The canonical fitter uses observed response, trial, design and
covariance entries. The shortcut accepts an explicit Boolean
mask or a mask derived from missing successes.

## 3a. Decisions and Rejected Alternatives

Use the training trial totals with the training means and mode.
Score the measured held counts with their own trial totals at
the training parameters.

## 4. Files Touched

The structured selector, shared observed canonical evaluator,
focused tests and existing rank tutorial carry these changes.

## 5. Checks Run

Production 9031046cd8cf719f1008fe02fc08cca24038dc10 passed 126
focused checks. The existing complete grouped workflow passed
its 16 folds and shortcut. The masked fixture and shortcut
also qualified four ranks and 16 folds, selecting (1,1).

## 6. Tests of the Tests

A hidden denominator is ignored, a measured held denominator
changes the score and changing it preserves the training fit.
An empty held fold retains the zero trial count and carries its
failure diagnostic.

## 7a. Issue Ledger

Independently fitted held scores differ by up to 0.000042 log
units in the paired fixture. At transferred R endpoints the held
scores agree within 2.76e-12.

## 8. Consistency Audit

The independent audit reconstructed the normalized likelihood,
trial totals and analytical derivatives over the observed state.
The pinned tutorial evaluates the same four held-group folds.

## 9. What Did Not Go Smoothly

A zero-trial reduction in the empty-held-fold test needed an
explicit initial total. Its diagnostic row now survives.

## 10. Known Residuals

The direct comparison establishes evidence for the frozen grouped
count layout. Predictive calibration and rank recovery require
separate checks.

## 11. Team Learning

Gather denominators and counts by the same observed-cell map
before differentiating the likelihood.

Memory receipt: both shortcuts retain all qualifying and failed
rank attempts and fold counts.

Golden Set: the 126 focused checks, complete grouped regression,
the paired observations and the reciprocal endpoint scores.

## 12. Cross-Product Coverage

The report covers the frozen masked grouped-logit fixture and
focused single-trial regressions. It does NOT cover alternative
links with missing data or mixtures of trial layouts.
