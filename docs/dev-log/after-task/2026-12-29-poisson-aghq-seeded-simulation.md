# Seeded simulation from saved Poisson quadrature fits

## 1. Goal

Use ordinary `simulate(fit)` for conditional and marginal training draws
on wide and long Poisson quadrature fits.

## 2. Implemented

The default redraws the unit scores. Conditional simulation uses the
saved modes. Both draw across the fitted cell grid before masking the
unmeasured counts. The method returns a cell-by-draw matrix, a named
matrix or a response-by-unit-by-draw array.

## 3a. Decisions and Rejected Alternatives

Reuse the existing retained Poisson sampler and its R random stream.
Accept explicit row order, unit factor order and loading signs so the
reference mode and stream order can be reproduced for a reordered fit.

## 4. Files Touched

The method is in `src/r_api_poisson_simulation.jl`. The paired oracle
and the post-fit guide show the supported saved-data calls.

## 5. Checks Run

Both R builds returned byte-identical tables. All 44 focused Julia
checks passed. Conditional and marginal calls matched 1,950 counts
and 30 masked positions. The guide rendered with both code blocks.
The existing Poisson kernel, Laplace bridge and simulation-rank tests
passed all 72 checks.

## 6. Tests of the Tests

The original ordinary Julia call stopped because it required a response matrix.
The long fixture reverses the input, masks two measured cells and
retains an entirely unmeasured unit. The independent R replay draws
at every position and verifies the resulting mask separately.

## 7a. Issue Ledger

The simulation row includes saved ordinary rank-one Poisson
quadrature. This adds one scoped case to an existing key.

## 8. Consistency Audit

The named matrix follows the model row order. The array restores
the response-by-unit grid. The explicit seed leaves the caller's
random stream unchanged.

## 9. What Did Not Go Smoothly

The long input's row order differs from the fitted Julia grid and
the unit factor order. The oracle exports both permutations.

## 10. Known Residuals

Nine assigned keys still await their existing work or approved
dispositions. The mandatory integrated checks are pending.

## 11. Team Learning

Check the latent draw order and the response draw order separately.
A missing row advances the response stream before it is masked.

## 12. Cross-Product Coverage

This covers rank-one saved Poisson quadrature training simulation.
It does NOT cover fresh-data simulation or nested quadrature.
