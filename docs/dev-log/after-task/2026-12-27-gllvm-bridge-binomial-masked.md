# Masked grouped binomial fits and simulation

## 1. Goal

Keep missing-success and zero-trial cells in the grouped binomial grid
and match conditional simulation across the paired Julia engines.

## 2. Implemented

The Julia fitting bridge accepts zero or missing trial totals when the
response mask excludes the cell. Ordinary Julia simulation and rank
residuals accept that same mask. The R naming candidate reads the trial
metadata with the same rule. Positive integer trials are required at
measured cells.

## 3a. Decisions and Rejected Alternatives

A missing or zero total represents no available trial at the masked
position and consumes no seeded draw. A known positive total at a
masked position retains its previous draw slot. The final simulation
matrix masks either type of unmeasured cell. R uses `NA`, and Julia uses
`missing`. Keep the trial metadata and response mask separate.

The explicit rule uses the conditional model and seed convention from
the earlier checked complete-data route. The paired tests align the
row order, trial totals and response labels before comparing counts.

## 4. Files Touched

The Julia bridge trial reader is in `src/bridge.jl`. The ordinary Julia
calls are in `src/r_api_binomial_simulation.jl`. The R naming candidate
updates its internal trial reader and corresponding help in
`R/julia-bridge.R` and `man/gllvmTMB_julia-methods.Rd`.

The new paired fixture is in `tools/r_oracle/bridge_binomial_masked.R`
and `.jl`. The earlier complete-data fixture now tests inconsistent
masks rather than expecting every missing response to fail. The README,
API and parity guides describe the retained positions and the R version
difference. The parity CSV, gates, check log, Ultra Plan, handoff and
agent log record the conditional fit scope.

## 5. Checks Run

The clean R pin and the R naming candidate fitted identical masked
logit, probit and complementary log-log models through genuine
JuliaCall. They agreed on likelihoods and fitted probabilities.
Ordinary Julia and the R naming candidate passed 84 paired checks.
Seeded counts matched exactly and the maximum rank difference was
9.33e-15. The exact masked examples ran and rendered. They matched
400 simulation positions and 394 rank rows.

The adjacent Julia mask and complete-Binomial suites passed
107 and 141 checks. The R bridge suite passed 656 assertions,
with three warnings and 23 JuliaCall-dependent skips. The separate
paired smoke tests used actual JuliaCall. The strict local Julia
site verified 33 source hashes, 39 pages and 25 navigation targets.
The refreshed local pkgdown reference passed the response-order
and trial-mask text checks.

The R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`,
and reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The fixture masks two grouped cells and one whole unit. The direct
fit variant keeps positive trial totals at three of the masked cells.
The expected draws come from an independent sequence of base R
binomial calls. Both masks preserve unmeasured positions, and the
positive totals change subsequent seeded draws. Bad trial counts at
measured cells still fail Julia simulation.

## 7a. Issue Ledger

Ten new cases bring the ledger to 674 across 119 of 284 keys.
Both deletion controls passed. Another 165 keys have no scoped case.
DS31 covers the paired candidate. DS32 records the clean R pin's
post-fit refusal.

## 8. Consistency Audit

The paired guide keeps the ordinary fitting verbs and explicit
simulation rule. R's trial reader and Julia's simulation helper both
check the mask before accepting a missing or zero trial total.
The native positional Julia calls still pass the complete-data checks.

## 9. What Did Not Go Smoothly

The first Julia check passed a matrix containing `missing` to the
conditional mode solver. That solver expects integers. The wrapper
now gives it zero placeholders and retains the mask for the result.

## 10. Known Residuals

The clean R package's original post-fit reader still rejects the
masked totals after fitting through the revised Julia bridge. The
conditional post-fit match uses the local naming candidate. Fresh
units, unconditional draws and broader Binomial designs remain open.

## 11. Team Learning

Positive trial counts and observed responses are separate facts.
For a seeded check, compare the draws at measured cells before and
after removing a trial total at a masked cell. The DRM lane received
the case and its stream rule.

Memory receipt: D-392 and the GLLVM masked Binomial agent log.
Golden Set: three links, six masked cells, a wholly masked unit,
known positive trials at masked cells, and both rank scales.

## 12. Cross-Product Coverage

One-axis wide grouped Binomial models with missed or zero-trial
cells, conditional training draws and simulation-rank residuals.

`does NOT cover`

Conditional post-fit behavior at the unmodified R pin, predictive
new data, unconditional simulation, or full-inventory acceptance.
