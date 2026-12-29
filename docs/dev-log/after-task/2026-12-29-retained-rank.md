# Simulation-rank residuals on retained fits

## 1. Goal

Expose an ordinary Julia rank report for the checked retained
Poisson, grouped binomial, NB1, NB2 and Gamma models.

## 2. Implemented

Use `residuals(fit; type = :simulation_rank)` and
`diagnostic_table`. The report uses conditional simulation by
default, with 50 draws. It returns normal or uniform ranks on the
fitted row positions and marks retained unmeasured responses.
Existing residual calls keep their native result and defaults.

## 3a. Decisions and Rejected Alternatives

For seeded ranks, simulate every retained row and then select
responses. The tie stream starts at seed plus one after selection.
Rank reports filtered afterward use a different tie sequence.

## 4. Files Touched

The ordinary route is in `src/r_api_count_missing.jl`. It shares
the rank calculation in `src/r_api_response_kernel_diagnostics.jl`.
The paired fixtures are driven by `tools/r_oracle/retained_rank.{R,jl}`.
The parity guide, README and Julia help show the explicit call.

## 5. Checks Run

Pinned gllvmTMB `217a2e6b3408e050da44018af4387ef4a8a3dc96`
and the naming runtime produced the same 71 CSVs. The 68
three-draw reports contain 16,196 rows across 17 fits. Of these,
16,072 rows are measured, 124 are masked, and 5,646 have ties.
Julia passed 36,573 assertions. The default 50-draw NB2
simulation agrees on all 20,000 counts at pinned coordinates.
Across independent fits the maximum link gap was 1.24e-5,
and draw 17 first differed on row 77. The copied wide and
long guides agree within 9.77e-15 on all 236 measured ranks.
Both local sites passed. Receipts are in
`../gllvm-runtime/retained-rank-1229/`.

## 6. Tests of the Tests

Across the selected reports, all 3,928 measured rows differ
from the corresponding rows filtered from the full rank
report. The oracle recreates the rank from each draw count
and the independent tie uniform. It also verifies the raw
draws before ranking them at the pinned NB2 coordinates.

## 7a. Issue Ledger

The ordinary retained simulation-rank report has a scoped
case on the registered residual method. Wider plotting
and residual types keep their own cases.

## 8. Consistency Audit

Grouped binomial ranks compare success counts and use stored
trial totals. The drop route numbers the remaining simulation
rows before response selection. The include route keeps a
missing status and consumes no tie draw for that row.

## 9. What Did Not Go Smoothly

The first 50-draw check compared independent NB2 fits.
The three-draw reports were unchanged, but the longer draw
sequence diverged. We check the seeded simulator at the
pinned coordinates and check the rank formula on each fit's
own draws.

## 10. Known Residuals

Matching seeds cannot guarantee identical draws after
independent fitting. The retained rank Q–Q figure, other model
structures, and the complete package gate remain open.

## 11. Team Learning

A masked simulation and its reported ranks use different
streams. Compare fitting coordinates, the initial draw stream,
and the selected tie draws as separate checks.

## 12. Cross-Product Coverage

The scope label `does NOT cover` applies to new-data ranks,
extended latent formulas and DRM.
