## 1. Goal

Compare structured NB2 ranks by the joint predictive density of held groups.

## 2. Implemented

The selector fits each training fold, records its held score or failure,
and refits the selected model after a complete grid.

## 3a. Decisions and Rejected Alternatives

Use two observed-curvature Laplace likelihoods at the same training
estimates, with a separate conditional mode for each data set.
The [scoring decision](../decisions/2026-12-14-nb2-blocked-rank.md)
gives the derivatives and provenance.

## 4. Files Touched

The changes are in the structured selector, the count rank fitters,
the focused tests, and the rank selection tutorial and reference.

## 5. Checks Run

`3ed37a63b` passes 346 focused assertions. The fixed fixture scores
16 of 16 folds and refits (0,2) on 400 cells. The landing contract
passes on the local integration.

## 6. Tests of the Tests

Held count changes leave the training parameters and likelihood
unchanged and move the held score. A grid with failed required folds
has no winner. Fold labels that split a measurement group are rejected.

## 7a. Issue Ledger

The [check log](../check-log.md) records the comparison and revisions.

## 8. Consistency Audit

An independent Astra 6.3 High review checked the scoring arithmetic,
the negative binomial derivatives and the R and Julia fold tables.

## 9. What Did Not Go Smoothly

The original Julia candidate grid scored 12 folds. The observed-mode
solve recovered the remaining four at the same outer gradient cutoff.

## 10. Known Residuals

The R and Julia optimizers use different checks. The margin between
the best and next candidate was about 0.094 on the shared fixture.

## 11. Team Learning

Folds need their own training likelihood check before subtraction.
The optimizer can fail even when the held density can be evaluated at
fixed parameters.

## 12. Cross-Product Coverage

This grid covers complete replicated NB2 log counts with two covariance
sources. It does NOT cover missing counts, rank recovery, predictive
calibration or uncertainty due to selecting ranks.
