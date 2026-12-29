# Long and wide Binomial variational example

## 1. Goal

Show the same rank-two Binomial variational model in both R data layouts,
alongside the ordinary Julia wide fit.

## 2. Implemented

The online parity guide now stacks the existing example and fits it with
`response = "response"` and `unit = "unit"` in R. The Julia recipe keeps
its quoted wide formula and explains how to prepare a long input table.

## 3a. Decisions and Rejected Alternatives

The example uses the same variational objective for both R layouts.
The current public long Julia Binomial formula fits with Laplace.

## 4. Files Touched

The fit example is in `docs/src/gllvmtmb-parity.md`. The documentation
ledger and check log record the replays.

## 5. Checks Run

Both copied R recipes ran in the pinned and naming runtimes, using
the archived compiled variational template. All 720 measurements
matched by unit and response. Both runtime comparisons gave an
objective gap of 2.22e-12, a loading covariance gap of 8.63e-9, a
sign-aligned score gap of 1.92e-9, and a posterior SD gap of 2.18e-10.
A standalone preview rendered both R calls and the Julia wide call.
The source reader audit passed.

## 6. Tests of the Tests

The test checks unique measurement keys and recovers the original
binary count from each key before comparing fits. It aligns latent
axis signs for scores and compares the loading product directly.

## 7a. Issue Ledger

DOC97 gains a documented, executed R long companion for DOC43's
rank-two Binomial variational fit.

## 8. Consistency Audit

The prior Julia wide fit evidence still matches its unchanged code
block. The rendered fragment shows the distinct layout requirements.
The combined final site build remains open.

## 9. What Did Not Go Smoothly

The first fresh R process omitted the conda compiler directory.
The replay used the established compiler path and template cache.

## 10. Known Residuals

A direct long Julia variational fit remains open. The exact tutorial
checks here use the complete Bernoulli data.

## 11. Team Learning

Alignment by unit and response detects a reshape error before
fitting. Comparing the loading product avoids a sign convention
in the covariance check.

## 12. Cross-Product Coverage

This covers the checked native R variational fit at
`217a2e6b3408e050da44018af4387ef4a8a3dc96` and `870c1414`.
It does NOT cover JuliaCall, the rank-two optimizer under other
families, or a public long Julia variational fit.
