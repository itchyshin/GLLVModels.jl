# After Task | Masked Poisson structured ranks

## 1. Goal

Fit and compare Poisson rank candidates with incomplete responses
using the same measured cells in each package.

## 2. Implemented

The selector gathers the design and covariance for observed cells
and evaluates the Poisson Laplace objective on those cells. It uses
an explicit Boolean mask or derives the mask from missing entries.

## 3a. Decisions and Rejected Alternatives

Training and joint likelihoods use the same trained parameters.
Variance release, when needed, is judged on training data. The
held outcomes are used after training for the predictive score.

## 4. Files Touched

The structured selector, Poisson evaluator, focused regressions
and rank tutorial implement and explain the workflow.

## 5. Checks Run

Julia production 7920528eef41845e8c117e95f88a5b2886f7373a passed 60
focused checks. The explicit comparison and shortcut qualify all
four information-criterion pairs and 16 blocked scores. The
reader at 5d9a8db05e3eb61eb1c3707d71fc8b4bedaf44ce selected (1,1)
and refitted 195 observed responses. The complete-data Poisson
blocked workflow also passed its 16-fold comparison and shortcut.

## 6. Tests of the Tests

Focused tests check finite differences, masks with hidden values,
underidentified observed designs, held perturbation and the
required-fold failure result.

## 7a. Issue Ledger

The bounded training-only variance release recovered the (1,1)
full-data likelihood within 4.2e-8 of R's. The largest final
independently fitted held-score difference was 0.0235 log units.

## 8. Consistency Audit

The independent likelihood review rechecked 21 endpoints from each
package and checked 420 single-coordinate variance increases. The
Julia score agrees within 4.78e-12 when replaying the R held endpoints.

## 9. What Did Not Go Smoothly

Initial gradients in log-SD coordinates were small at several
endpoints whose likelihood increased under a variance perturbation.
The bounded retry uses training scores and rejects unresolved probes.

## 10. Known Residuals

Narrower variance steps can improve training likelihoods by less
than 0.00009 log units. Optimization evidence remains local to the
tested parameters and directions.

## 11. Team Learning

Carry the observed-cell map into both the derivative and the
covariance geometry check. Report any required fold that cannot fit.

Memory receipt: restarts and probes use training data only.

Golden Set: the 60 focused checks and the four-rank, four-fold
fixture with paired exact tutorial readers.

## 12. Cross-Product Coverage

This task checks the ordinary Poisson route with the paired
two-source fixture. It does NOT cover other masked likelihoods
or predictive calibration.
