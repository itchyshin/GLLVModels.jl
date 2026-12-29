# Zero-truncated count variational fits in both data layouts

## 1. Goal

Show how to fit zero-truncated Poisson and NB2 models with two
latent axes from either input layout.

## 2. Implemented

The guides add the ordinary R long formulas and a keyed reshape
for Julia's ordinary wide variational formulas.

## 3a. Decisions and Rejected Alternatives

Keep the original positive-count fixtures and include policy.
Use the original count values in both layouts. A count of one
contributes to the likelihood and a missing value keeps its position.

## 4. Files Touched

The worked examples are in `docs/src/gllvmtmb-parity.md`. The
executed snippets, fit outputs and standalone renders are in
`../gllvm-runtime/va-trunc-count-reader-long-1230/`.

## 5. Checks Run

The Poisson model retains 1,330 positions and scores 1,321 counts.
The NB2 model retains 1,610 positions and scores 1,601 counts.
The measured values include 465 and 320 ones, respectively. The R
layout likelihood bound differences were 3.85e-9 and 2.44e-9.
All 26 Julia checks passed.

## 6. Tests of the Tests

Check the count at each actual fitted unit-response index in R.
Compare the missing-cell masks before inspecting the objective.
Reverse the Julia input rows and verify that the reshape recovers
the original table.

## 7a. Issue Ledger

This adds documentation evidence to DOC97. Nine assigned API
keys remain with their owners.

## 8. Consistency Audit

Check loading covariance independently of score orientation.
For NB2 also compare each fitted size in formula response order.
Both standalone renders include the original definitions and the
paired long input.

## 9. What Did Not Go Smoothly

The R fits returned slightly different values when the layout
changed. The largest difference between fitted
NB2 sizes was 2.61e-5. The guide still explains why large sizes can be weakly determined.

## 10. Known Residuals

The final integrated Documenter and pkgdown runs remain pending.

## 11. Team Learning

In a truncated count model, compare observed values and measured
cell identities instead of assuming that matching row counts means
the truncation and missing response rules were applied consistently.

## 12. Cross-Product Coverage

These examples cover the rank-two zero-truncated Poisson and NB2
variational fits on the specified fixtures. This check does NOT cover a
direct Julia long variational formula, weak-size NB2 solutions
or the final site builds.
