# Binomial variational fits in both data layouts

## 1. Goal

Show both layouts for the rank-one grouped counts, rank-two
binary model, and grouped comparisons of three binomial links.

## 2. Implemented

The guides show R long formulas and keyed Julia reshapes that use
the ordinary wide variational fit. Reshaping grouped outcomes
keeps successes and failures together.

## 3a. Decisions and Rejected Alternatives

Preserve the fitted links and the chosen variational objectives.
Use Gauss–Hermite for the probit and cloglog examples and the
Jaakkola–Jordan bound for the logit example in the link guide.

## 4. Files Touched

The examples are in `docs/src/gllvmtmb-parity.md`. The clean
scripts, logs, and standalone renders are in
`../gllvm-runtime/va-binomial-reader-long-1230/`.

## 5. Checks Run

The grouped and binary examples use 478 and 720 outcomes,
respectively. The additional grouped fixture retains a zero-trial
position and fits 479 outcomes. The link comparison uses 723
outcomes with each link. Both R builds agree on the fitted keys,
success counts, trial totals, links and objectives. All 40 focused
Julia checks passed.

## 6. Tests of the Tests

Check the compiled success count and trial total against the
original data at each measured fitted index. In Julia, reverse the
long rows before reshaping and compare both count columns.

## 7a. Issue Ledger

The examples contribute to DOC97. Nine assigned API keys remain
with the existing owners.

## 8. Consistency Audit

Compare objective values within each link and method. The largest
R layout difference is 1.86e-9 in the rank-one Gauss–Hermite
example. In Julia the keyed reshape gives identical fitted values
and objective within each checked layout pair.

## 9. What Did Not Go Smoothly

The initial reader render contained an extra code fence in the
rank-two section. Extracting the full Julia code block corrected
the render and preserved the checked example.

## 10. Known Residuals

The final integrated Documenter and pkgdown runs remain pending.

## 11. Team Learning

Check the recorded objective family as well as the link. A logit
fit can use either variational objective.

## 12. Cross-Product Coverage

This check covers both binomial layouts on the observed fixtures
and the three specified link and objective choices. It does NOT cover
direct Julia long variational formulas or the final site builds.
