# Seeded zero-inflated simulation and ranks

## 1. Goal

Match pinned R's conditional and marginal fitted-row simulation and
simulation-rank residuals for zero-inflated Poisson, NB2 and grouped
binomial fits through ordinary Julia calls.

## 2. Implemented

`simulate(fit; rule=:gllvmtmb)` returns one row per fitted measurement
and one column per replicate. An explicit seed uses the pinned R stream.
The default redraws the unit scores. `condition_on_RE=true` keeps the
fitted modes. Ordinary `residuals(fit; type=:simulation_rank)` makes the
same draws and uses the next seed to randomize tied count ranks.

## 3a. Decisions and Rejected Alternatives

R draws the full fitted unit score vector before each replicate's
structural-zero tests. A nonstructural row then draws from its count
family. A zero-trial response contributes no simulation row. An entirely
unmeasured unit can still be a retained R factor level. Its latent draw
is kept to preserve the subsequent RNG positions. `unit_order` follows
that factor order when it differs from the Julia training columns.
The existing positional Julia matrix simulation remains available.

## 4. Files Touched

`src/r_api_zi_simulation.jl` routes the public simulation call and reuses
the existing R samplers. `src/r_api.jl` includes it and
`src/r_api_diagnostics.jl` adds the rank report. The paired oracle uses
`tools/r_oracle/zi_simulation.R` and `.jl`, and the earlier residual
test still checks its type validation. The public API and
response-family guides and README link to the paired tutorial.

## 5. Checks Run

The clean R pin and the naming candidate produced 52 identical tables.
All 608 focused Julia checks passed. They cover independently generated
R reference draws, shared fitted coordinates, and full and selected
simulation ranks in both normal and uniform scales. The fixture checks
declared unit levels in reverse order with four omitted measurements.

All 260 exact residual and 183 native fitter and post-fit checks passed.

In clean tutorial sessions, all 1,080 counts agreed exactly. All 120
fitted row IDs, counts and response labels matched. Their rank
probabilities agreed within 5e-16. Both tutorials rendered locally.
The Julia process had neither R nor Rscript on its search path.

The local Julia build verified 48 source hashes, 39 HTML pages and 25
navigation targets. The new guide and both links render correctly.
The existing R simulation and rank references passed.

The R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The oracle reconstructs R's conditional and marginal draws with its base samplers.
Matching one replicate to the first of three detects a different initial RNG
position. Dropping an omitted response or an entire unit score as if they were
the same event shifts the later R stream. Exact and simulation-rank reports
have separate regressions.

## 7a. Issue Ledger

Seven cases bring the ledger to 801 scoped cases across 132 of 284
inventory entries. Another 152 have no scoped case. The pin and both ledger
deletion controls passed.

## 8. Consistency Audit

The paired example uses the same training measurements, fitted-row
simulation shape and conditioning option. It selects a response in
the rank calculation after generating the simulation matrix.
Julia's established response-by-unit simulation still uses the
positional call.

## 9. What Did Not Go Smoothly

The first reordered fixture assumed that removing a unit's observations
removed its factor level. Pinned R retained the level. The fixture now
checks that the level has no observed row and still consumes one latent
score per axis in every marginal replicate.

## 10. Known Residuals

Simulation for new data, masked models outside the checked grid and
more complex unit tiers require their own contracts. Plots are outside
this checkpoint. The separate R and Julia covariance probe provides a
starting point for checking `extract_Omega` and its reported tiers.

## 11. Team Learning

Keep measured row order and retained factor-level order distinct in a
seeded simulation. A missing measurement can affect the output shape
without changing the number of latent draws.

Memory receipt: D-392 and the seeded zero-inflated simulation evidence.
Golden Set: conditional and marginal first replicates, reversed levels,
an empty retained unit and tied count ranks.

## 12. Cross-Product Coverage

Fitted-row simulation and rank residuals for the checked rank-one
Poisson, NB2 and grouped binomial zero-inflated fits.

`does NOT cover`

New-data simulation, other fitted structures, predictive plots or
final full-inventory site verification.
