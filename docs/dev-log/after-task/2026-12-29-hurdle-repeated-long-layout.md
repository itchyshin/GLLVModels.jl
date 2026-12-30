# Repeated long counts in the hurdle rank guide

## 1. Goal

Show how to use repeated long counts with the hurdle Poisson blocked
rank selector in R and Julia.

## 2. Implemented

The guide now shows a keyed reshape that carries the supplied fold
into each reconstructed wide measurement. Both examples run the
same fitted formula before and after reshaping.

## 3a. Decisions and Rejected Alternatives

The selector requires a wide formula in both packages. The long
example keeps each original measurement ID and the fold for its
unit. It keeps measured zeros and missing counts as separate states.

## 4. Files Touched

The example is in `docs/src/gllvmtmb-parity.md`. The paired assertions
are in `tools/r_oracle/hurdle_repeated_long_layout.jl`. The candidate
and pinned R outputs and the rendered example are saved in
`../gllvm-runtime/hurdle-repeated-long-layout-1230/`.

## 5. Checks Run

Both R builds returned byte-identical fold tables and refit likelihoods.
All 28 Julia assertions passed. The largest difference in held-out
fold log score was 1.10e-6. The standalone preview rendered both
languages and the fold-count explanation.

## 6. Tests of the Tests

The example reverses the long rows before reshaping. The Julia check
recounts positive, zero and missing held responses from the input
and checks them against R's explicit fields. Julia's measured and
positive totals also recover the zero count by subtraction.

## 7a. Issue Ledger

The new case contributes to the named rank selector and the paired
documentation checks. The nine assigned keys remain open.

## 8. Consistency Audit

Each unit stays in one fold and all five measurements per unit are
retained. The model sees 198 measured outcomes. The 54 measured zeros
enter the occurrence fit, and the 144 positive outcomes enter both
the occurrence and count fits.

## 9. What Did Not Go Smoothly

Both selectors refuse a direct long formula. The guide shows the
reshape before fitting, and gives the arithmetic for recovering the
zero and missing counts from Julia's fold totals.

## 10. Known Residuals

The final package and site checks still require the frozen revisions.

## 11. Team Learning

A reshaped hurdle input must preserve the outcome used by each
stage. Matching total row counts would miss a zero turned into a
missing outcome.

## 12. Cross-Product Coverage

This verifies rank-zero hurdle Poisson with replicated units and
blocked folds. It does NOT cover hurdle NB2, Beta or other rank grids.
