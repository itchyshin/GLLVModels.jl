# Pinned R draws for balanced two-level Gaussian simulations

## 1. Goal

Reproduce the pinned gllvmTMB draws from the public Julia
`simulate_unit_trait` on balanced two-level data.

## 2. Implemented

With `r_compat = true`, Julia accepts an R seed and per-response
observation variances. The simulator draws the between-unit and
within-unit effects in R order. Its seeded path skips normals for
zero standard deviations. The returned table preserves the unit,
observation and response keys.

## 3a. Decisions and Rejected Alternatives

The explicit seed uses the existing Julia implementation of the
pinned R stream. Existing Julia calls with a supplied RNG retain
their draw counts and native defaults. The R-shaped table retains
its field names. The paired guide exposes `response` for the next
analysis step.

## 4. Files Touched

The implementation and docstring are in `src/postfit_tables.jl`.
The paired checks are in `tools/r_oracle/unit_trait_simulation.R`
and `.jl`. The parity guide and post-fit tables page show the
paired calls. The native variance patch from #1949 applies cleanly
to the changed source in a dry run.

## 5. Checks Run

The two R builds produced eight byte-identical tables. All 71
paired tests, 66 RNG replay tests and 794 neighboring post-fit
checks passed. The pinned oracle covered 1,074 values. The largest
absolute difference was 4.89e-15. Both tutorials ran and rendered.
All 108 tutorial row keys matched and the maximum value gap was
4.00e-15.

The local Julia site passed 60 source hashes, 39 pages and 25
navigation checks. The rendered paired example, Julia help and
existing pinned R references passed.

R oracle: `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base: `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Julia reference main: `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The tests compare individual data keys and generating parameters.
They cover all omitted components, unequal loading ranks, scalar
and per-response observation variance, recycled unit variances
and zero standard deviations. They check state before and after
the seeded calls and exercise six R design refusals.

## 7a. Issue Ledger

The seeded simulator adds one newly tested inventory entry.
The ledger has 847 scoped cases across 146 of 284 pinned entries.
A further 138 entries have no scoped case. The export and method
deletion checks passed.

## 8. Consistency Audit

The custom Julia RNG replay consumes the same normals as before.
The R seed-option test uses the same omitted component rules
and row shape as the existing compatibility path. The native
matrix return and its truth layout still pass the prior checks.

## 9. What Did Not Go Smoothly

The matched stream required a distinction between supplied zero
variance and an ordinary Julia draw multiplied by zero. The
explicit R path skips the draw, and the earlier Julia replay
keeps its own draw consumption.

## 10. Known Residuals

The native variance-validation PR and reference scorecard stay
with their owners. R and Julia caller-level input coercions and
the wider simulator inventory have separate coverage.

## 11. Team Learning

Zero variance affects assignment of later random numbers. Test a
zero within-unit or observation slot in a fixture that still uses
the stream after that slot.

Memory receipt: D-392, D-394 and the GLLVM route manifest.
Golden Set: full defaults, both variance tiers, scalar and vector
observation variance, seeded state and native RNG replay.

## 12. Cross-Product Coverage

This checkpoint covers the public balanced Gaussian simulator
and the checked R seeded long-table route.

`does NOT cover`

Other simulators, unbalanced designs, estimator recovery,
coverage of confidence intervals or site publication.
