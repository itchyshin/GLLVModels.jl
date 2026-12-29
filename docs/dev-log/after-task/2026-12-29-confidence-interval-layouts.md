# Poisson confidence intervals in wide and long format

## 1. Goal

Show both ordinary Julia formulas on one data set in the confidence-interval guide.

## 2. Implemented

The guide now fits the same two response intercepts from wide and long
counts. It shows Wald, profile and bootstrap calls on the retained fit and
explains how to check the number of successful refits.

## 3a. Decisions and Rejected Alternatives

The worked example uses no latent variables so the reader can run the
bootstrap quickly and check the estimate against the sample mean.
The adjacent text still explains inference when the caller supplies a matrix.

## 4. Files Touched

Updated the confidence-interval guide, the DOC97 checkpoint and the check log.

## 5. Checks Run

The exact Julia example passed 11 checks on 24 measurements.
Both layouts returned the same three intervals, with 40 successful
bootstrap refits each. Native R and the R naming candidate fit the
same data both ways and returned identical Wald and profile bounds.
The largest R and Julia bound differences were 4.79e-8 for Wald and
6.43e-5 for profile. The standalone render contains the exact replayed
code. The 27-file reader check passed.

## 6. Tests of the Tests

The log sample mean and inverse square root of the total count check the
Wald estimate and standard error independently. The closed-form Poisson
likelihood gives maximum profile cutoff errors of 0.000321 in Julia and
0.001535 in pinned R.

## 7a. Issue Ledger

Adds evidence to DOC97. No API key changes status.

## 8. Consistency Audit

The wide call uses responses and the long call names response and unit.
The example fits one intercept per response, and beta[1] refers to a in
both layouts. The previous example used a caller-supplied response matrix.

## 9. What Did Not Go Smoothly

The first independent cutoff assertion used a tolerance intended for an exact
root solve. These public calls return approximate roots. We measured the
deviance errors directly and kept the separate paired bound check.

## 10. Known Residuals

This slice checked the opening guide in a standalone render. The site-wide
layout audit and final integrated builds remain open.

## 11. Team Learning

An intercept-only Poisson example permits checks on the closed-form likelihood
on the same data used to verify formula and interval behavior.

## 12. Cross-Product Coverage

The R comparison uses native TMB at 217a2e6b and the local naming build at
870c1414. The bootstrap comparison is between the two ordinary Julia layouts.
This replay does NOT cover latent-rank, weighted or missing-response fits.
