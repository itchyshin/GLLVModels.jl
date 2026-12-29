# Simulation and rank residuals for known-SD Gaussian units

## 1. Goal

Match the pinned R simulation and rank-residual behavior for the
complete known-SD Gaussian dependent unit model.

## 2. Implemented

Ordinary Julia `simulate` works on training rows and stacked new
rows. Training draws can condition on fitted unit effects or redraw
them. Fresh draws use the corresponding fitted means. Explicit
`loading_signs` and `unit_levels` reproduce the reference factor
when covariance alone does not specify the exact seed mapping.
Ordinary `residuals` also supports `type = :simulation_rank`.

## 3a. Decisions and Rejected Alternatives

A QR factor of the transposed spectral representation yields a
lower factor without squaring the condition number. Draw the full
unit stream in factor order before the observation stream. For
ranks, use the simulation stream first, then draw tie uniforms
from seed plus one on the selected rows.

## 4. Files Touched

The known-SD Julia fit file defines simulation and rank dispatch.
The response-coefficient diagnostic file shares the rowwise rank
report with its existing public method. The R and Julia runners
named `known_scale_gaussian_dep_simulation` exercise the new route.
The parity guide and decision note describe the seed mapping.

## 5. Checks Run

All 249 focused, 158 exact residual and 467 response-coefficient
checks passed. The 24 reference tables match the R naming
candidate byte for byte. Both inventory deletions were detected.

Clean R and Julia runs matched all 768 ordered simulation
draws and 64 selected rank probabilities within their tolerances.

The audit verified both layouts, the data download, all 39
rendered Julia pages and 25 navigation targets. The existing R
candidate passed its 369-page audit.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

Wide source rows and long model rows are tested independently.
One R fit reverses the declared unit order while retaining input
rows. The selected rank uniforms are checked separately from a
subset of the full report. Missing fresh rows still occupy their
places in the normal stream. A rank-deficient fit checks the
lower factor against its covariance.

## 7a. Issue Ledger

Two scoped cases record simulation and simulation-rank residuals
for the complete known-SD dependent unit model. Inventory counts
and the deletion controls are recorded in the local receipts.

## 8. Consistency Audit

The shared report retained the earlier response-coefficient
simulation and rank outputs, including missing rows. Exact Gaussian
CDF residuals retained their original output and selection rules.
Both R builds replay the same checked tables.

## 9. What Did Not Go Smoothly

Changing the R optimizer or the input layout can flip loading
signs with nearly the same covariance. Marginal simulations then
have the same distribution but assign same-seed draws differently.
The explicit orientation and order options reproduce each checked
reference case.

## 10. Known Residuals

Native defaults in earlier Julia methods remain in place. The
exact marginal comparison is scoped to the measured factor
orders and loading signs. Locale-specific default unit ordering,
fitted-mode uncertainty, broader plotting, and the omitted-scale
Gaussian model remain open.

## 11. Team Learning

Compare the seed-to-row mapping as well as the covariance. R draws
rank uniforms after selecting responses. Requesting a subset can
change rank values compared with selecting rows from a full report.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: conditional, marginal and fresh streams, two layouts,
declared unit factor order, ranks and caller RNG.

## 12. Cross-Product Coverage

The paired fixtures use complete Gaussian dependent-unit training
data, one independent group per unit and positive known observation SD.

Does NOT cover weighted or incomplete training fits, estimation of
the observation SD, or alternate grouping structures.
