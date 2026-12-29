# Poisson diagnostics in both data layouts

## 1. Goal

Show how to check conditional residuals and count frequencies after
fitting the same Poisson model in either layout.

## 2. Implemented

The guide now shows how to call the Q–Q plot and rootogram on the
long fit in both languages. It explains how to align the R residual
tables by unit and response.

## 3a. Decisions and Rejected Alternatives

Use the preceding fit examples and their original data. Keep the
diagnostic seed, simulation count and pooled upper bin consistent
with the wide example.

## 4. Files Touched

The guide changed in `docs/src/gllvmtmb-parity.md`. The documentation
ledger, check log and phase snapshot record the result. Executed
scripts, logs and figures are in
`../gllvm-runtime/poisson-diagnostics-layouts-1230/`.

## 5. Checks Run

Both R fits agree on all 400 keyed observations and 40 observed bin
counts. The largest keyed CDF difference is 7.05e-11. Eight focused
Julia checks passed. The Julia CDF bounds, randomized residuals and
estimated expected bin counts agree exactly between layouts.

## 6. Tests of the Tests

The R comparison recovers the fitted unit and response keys from
each table's row indices, then checks that every key is unique
before sorting the results. It checks observed counts independently
of expected counts from simulation.

## 7a. Issue Ledger

This adds paired documentation evidence to DOC97. The nine
assigned API keys remain open.

## 8. Consistency Audit

Both long calls use the same options as the original wide calls.
Julia receives the original response matrix in fitted unit order.
The R and Julia rootograms were saved from the ordinary methods.

## 9. What Did Not Go Smoothly

R uses a different fitted cell order for the two layouts. The same
seed can therefore give different residuals even when the keyed CDF
bounds agree. In the checked example, the largest randomized
residual difference was 1.39 and the largest expected bin count
difference was 0.373.

## 10. Known Residuals

The full local Documenter and pkgdown runs remain part of final
integration. This check uses the Poisson example's complete counts.

## 11. Team Learning

Check fitted cell keys and CDF bounds before comparing randomized
residuals from two input layouts.

## 12. Cross-Product Coverage

The executable guide covers the ordinary Poisson fit, residual
table, Q–Q plot and rootogram in R and Julia. It does NOT cover
other families or the final site builds.
