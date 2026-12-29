# Grouped Gamma conditional training outputs

## 1. Goal

Match the pinned R Julia engine on ordinary grouped Gamma training predictions,
conditional simulation and residuals.

## 2. Implemented

The ordinary wide Julia formula accepts an explicit include policy for masked
Gamma responses. The verified model uses a log link, one latent axis and a
separate fitted shape for every response.

The ordinary post-fit methods provide labeled fitted means, link predictions,
seeded conditional draws, response and Pearson residuals, and simulation-rank
residuals. They use the response grid supplied by the caller and keep each
cell's original response and unit.

## 3a. Decisions and Rejected Alternatives

Julia's default fit still estimates a shared Gamma shape. The paired Julia call
sets `disp_group = :species` to estimate one shape per response. The pinned R
default refuses the model. Its explicit opt-in warns about a shared shape, even
though the fit returns four distinct shapes. The R admission check stays open
under DS35 and R pull request #2258.

For each fitted mean `mu` and shape `alpha`, the simulation uses Gamma scale
`mu / alpha`. Pearson residuals use the corresponding standard deviation
`mu / sqrt(alpha)`. The explicit bridge rule uses the existing verified Gamma
random stream for seeded draws.

## 4. Files Touched

The wide fit changes are in `src/r_api.jl`. The shared bridge methods for NB1,
NB2 and Gamma are in `src/r_api_grouped_simulation.jl`. The R and Julia fixtures
are `tools/r_oracle/bridge_gamma.R` and `.jl`. The README, API reference and
parity guide link the paired example. The inventory, acceptance gates and check
log record the verified scope.

## 5. Checks Run

A clean pinned R build and the R response-naming candidate used genuine
JuliaCall on the complete and masked fixtures. The paired checks passed all
131 assertions. The neighboring suite passed another 268 assertions, including
the seeded Gamma kernel and the grouped negative-binomial post-fit calls.

The exact R and Julia examples ran in fresh sessions and rendered locally.
Julia had neither R nor Rscript on its search path. The examples matched 400
simulation positions and 394 measured rank rows. The largest absolute
differences were 4.98e-14 for the draws and 8.89e-15 for the rank residuals.

The local Julia build verified 35 source hashes, 39 HTML pages, 25 navigation
targets, and the new guide and API links. The existing local R methods
reference also passed.

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The R fixture independently replays each seeded simulation with the fitted
response-specific shape and scale. The masked fixture contains two missing
measurements and a wholly unmeasured unit. It checks simulation positions,
measured rank rows, conditional means, and the shared-shape Julia default on
complete data.

## 7a. Issue Ledger

Twelve cases bring the ledger to 710 scoped cases across 119 of 284 keys.
The export and S3 deletion controls passed. Another 165 keys have no scoped
case. DS34 records the tested Gamma workflows and DS35 remains open for R
admission.

## 8. Consistency Audit

The example uses `responses(...)` in both languages and the ordinary Julia
namespace. The link table contains one row per response-unit cell. The
simulation output preserves the unmeasured positions and the rank table keeps
the measured subset in its original order.

## 9. What Did Not Go Smoothly

Reading the initial Gamma TSV back into R moved one fitted shape by
about 3e-7. The corrected R fixture fits its original binary values. Julia
reads a 17-digit copy of those values. That correction restored agreement
without loosening the fit comparisons.

## 10. Known Residuals

The numerical checks cover the ordinary one-axis Gamma model without offsets.
Fresh-data prediction, unconditional draws, other Gamma designs and the
pinned R admission change need separate evidence.

The next Beta pilot confirmed R's seeded conditional draws on the two masks.
One fitted precision exceeded 3e11 in both fits. Use a stable interior fixture
for the next paired Beta fit before using this pilot as numerical evidence.

## 11. Team Learning

The DRM lane received the precision and shape checks. For comparisons this
sensitive, keep a binary copy for the engine that generated the measurements
and verify the text transfer before attributing a difference to the fitter.

Memory receipt: D-392 and the GLLVM grouped Gamma verification receipt.
Golden Set: both Gamma grids, both rank scales, original response-unit labels,
and the native shared-shape fit.

## 12. Cross-Product Coverage

Ordinary one-axis grouped log-link Gamma on complete and masked wide training
data, with the explicit R admission option and the checked conditional
post-fit methods.

`does NOT cover`

Gamma covariate and offset designs, unconditional or new-data simulation,
other family workflows, or full-inventory acceptance.
