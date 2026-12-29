# Beta and beta-binomial variational fits in both data layouts

## 1. Goal

Show the two input layouts for the rank-two Beta and grouped
beta-binomial models, with a fitted precision for each response.

## 2. Implemented

R uses native long formulas. Julia reshapes by unit and response
before fitting. For the grouped fit, the reshape keeps each
success count paired with its failure count.

## 3a. Decisions and Rejected Alternatives

Use the existing masked examples with seven responses. Keep the
fourth grouped response's trial-total expression in the wide Julia
formula and reconstruct its total from the two long count columns.

## 4. Files Touched

The paired examples are in `docs/src/gllvmtmb-parity.md`. The
executed snippets, outputs and standalone previews are in
`../gllvm-runtime/va-beta-reader-long-1230/`.

## 5. Checks Run

The Beta fits retain 1,330 positions and measure 1,321 proportions.
The grouped fits retain 1,330 positions and score 1,320 trial groups,
including 53 with zero successes and positive trials. A retained
zero-trial group contributes no likelihood. The R layout gaps in
the variational bound are 6.36e-10 for Beta and 8.92e-9 for grouped
beta-binomial. All 27 Julia checks passed.

## 6. Tests of the Tests

The R comparison checks the actual successes and trial totals
at each measured fitted index. Reversing the Julia input rows
checks that the reshape restores the correct count pairs.

## 7a. Issue Ledger

This adds paired layout evidence to DOC97. The nine assigned API
keys remain with their owners.

## 8. Consistency Audit

The Beta fit's layout comparison checks its objective, loading
covariance and seven precisions separately. The grouped comparison
checks the matching likelihood population as well as the recorded
position count.

## 9. What Did Not Go Smoothly

Pinned R rejected a literal zero-trial row in the long grouped
formula, although the wide formula retained its position. In the
long example, mark both count components missing at that row.
The include policy retains the position and its zero likelihood
contribution. The reported count pairs for measured rows agree.

## 10. Known Residuals

The full local Documenter and pkgdown acceptance runs remain pending.

## 11. Team Learning

A success fraction can hide a changed trial denominator. Verify
both stored counts before comparing the grouped fitted results.

## 12. Cross-Product Coverage

This check covers the two masked variational fits at rank two.
It does NOT cover a direct Julia long variational formula, other
response families or the final site builds.
