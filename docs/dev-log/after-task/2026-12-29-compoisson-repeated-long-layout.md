# Read long repeated counts for COM-Poisson rank selection

## 1. Goal

Show how to use a long count table with the documented blocked
COM-Poisson rank selector while preserving repeated measurements.

## 2. Implemented

The paired guide now shows the wide formula and a keyed reshape from
long data in both languages. The reshaped table uses the same formula
and unit-level folds as the direct wide example.

## 3a. Decisions and Rejected Alternatives

Both packages refuse a direct long formula on this route. The reshape
uses an original measurement ID and a response label. A unit ID alone
would merge repeated observations. Missing responses keep their place
in the input.

## 4. Files Touched

The examples are in `docs/src/gllvmtmb-parity.md` and the assertions are
in `tools/r_oracle/compoisson_repeated_long_layout.jl`. The exact guide
executions and standalone preview are in
`../gllvm-runtime/compoisson-repeated-long-layout-1230/`.

## 5. Checks Run

Both R builds produced byte-identical refit and fold tables.
All 29 Julia assertions passed. The largest absolute fold-score
difference from pinned R was 4.95e-11. Each fold held out 35 counts
across six units. The standalone guide rendered both code pairs.

## 6. Tests of the Tests

The long rows are reversed before reshaping. The unit and response keys
identify only 24 pairs, while the measurement and response keys identify
72. Both layouts still contain 70 measured counts. The checks compare
fold sizes and scores as well as the final fitted likelihood.

## 7a. Issue Ledger

These are scoped cases for the existing formula and rank selector
keys. The nine assigned keys and the final integrated checks remain
open.

## 8. Consistency Audit

The reshape preserves the unit labels used to align both kernels and
keeps each unit in its original fold. Both examples retain measured
zeros and the two missing counts.

## 9. What Did Not Go Smoothly

A formula with one `value` column is refused by both packages.
The guide explains the required wide input at the point where the
reader starts from long measurements.

## 10. Known Residuals

The guide tests the replicated rank-zero model. The previously documented
unreplicated high-rate fold retains its separate optimizer findings.

## 11. Team Learning

When the same unit has repeated observations for each response,
the reshape needs a measurement key as well as the grouping key.

## 12. Cross-Product Coverage

This covers the documented two-kernel COM-Poisson example with
replicated units and blocked folds. It does NOT cover additional
families, unreplicated high-rate refits or other rank configurations.
