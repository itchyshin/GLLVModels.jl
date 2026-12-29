# Gaussian simulation and rank residuals for the R Julia engine

## 1. Goal

Match the checked conditional Gaussian draws and simulation-rank
residual tables from the pinned R Julia engine through ordinary
Julia post-fit calls.

## 2. Implemented

`simulate(fit; rule = :gllvmtmb_julia)` conditions on fitted
scores and returns labeled cell-by-draw output. With the same
rule, `residuals(fit; type = :simulation_rank)` returns a
diagnostic report with uniform or normal ranks. The
simulation output keeps unmeasured cells. The rank table
drops them and keeps the original row indices.

## 3a. Decisions and Rejected Alternatives

The R rule keeps the response-by-response RNG stream separate
from the response-fastest output layout. Seeded ranks use
`seed + 1` and compute ranks before selecting a response.
The default Julia simulation still draws new latent scores
and returns an array. Exact seeded comparisons here use
matched fitted unit order.

## 4. Files Touched

The public methods are in `src/r_api.jl` and the R-compatible
draw and rank logic is in `src/r_api_wide_gaussian_simulation.jl`.
Paired checks are in `tools/r_oracle/bridge_gaussian_simulation.R`
and `.jl`. The README, API guide and ledgers describe their scope.

## 5. Checks Run

All 54 paired tests passed. The maximum differences were
7.33e-15 for draws and 1.03e-14 for rank residuals. Both R
versions used genuine JuliaCall for the complete fit. The
mask check used values from the actual masked Julia fit in
the pinned R post-fit methods. The exact guide blocks ran
and rendered, matching 400 keys for draws and ranks.

The neighboring bridge and Gaussian suites passed 116 and
75 checks respectively.

The strict local Julia build verified 28 source hashes, 39 HTML
pages, 25 navigation targets and the new tutorial link. The
refreshed local R methods reference passed.

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`
and reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The suite independently verifies matrix names, measured
positions, first-replicate identity, and original row
indices. A response selected after randomization keeps the
same ranks as the corresponding rows of the full report.

## 7a. Issue Ledger

Four cases bring the ledger to 651 across 118 of 284
keys. The export and S3 deletion controls passed. Another
166 keys have no scoped case. DS28 records the new coverage.

## 8. Consistency Audit

The examples use the same ordinary Julia namespace as
fitting and prediction. The R Julia-engine rule refuses
fresh units and random-effect redraws. The native simulation
still supports unconditional training draws.

## 9. What Did Not Go Smoothly

Using the fitted cell layout as the RNG layout would
assign the same seeded Gaussian sequence to different cells.
The R oracle and the Julia implementation handle those two
orders separately.

## 10. Known Residuals

Other simulation families still need evidence. The masked
Gaussian check uses a shared fitted payload, so it does not
establish equality of separately estimated masked fits.

## 11. Team Learning

Match both the order in which random numbers are consumed
and the order of the result. The DRM lane received the
response-wise and seed-plus-one details.

Memory receipt: D-392 and the GLLVM wide notices and Gaussian simulation agent log.
Golden Set: complete embedded Gaussian, the masked fitted
payload, three draws, first-replicate identity and both rank scales.

## 12. Cross-Product Coverage

Complete and masked wide one-axis Gaussian fits with
conditional training draws and the checked R rank residuals.

`does NOT cover`

Other response families, independent masked Gaussian fit
equivalence, or final full-inventory acceptance.
