# Grouped NB1 and NB2 conditional training outputs

## 1. Goal

Match the pinned R Julia engine for ordinary grouped NB1 and NB2 fitting,
training predictions, conditional counts and residuals.

## 2. Implemented

The ordinary quoted Julia formula accepts NB1 with one dispersion per
response. Both negative-binomial families accept an explicit include
policy for masked training cells. Ordinary Julia post-fit calls expose
labeled fitted means, link tables, conditional simulations and response,
Pearson and simulation-rank residuals.

## 3a. Decisions and Rejected Alternatives

The seeded stream draws one Gamma rate and then one Poisson count at
each cell. NB1 uses the fitted mean divided by linear dispersion as
the Gamma shape. NB2 uses the fitted response-specific size. The
simulation draws in response order and then puts the count in the
labeled response-unit output. Masked positions stay in the simulated
matrix and are excluded from the rank table.

The Julia default for the existing positional methods is preserved.
The new rule uses the conditional training scores. Explicit formats
select the R labels and table layout.

## 4. Files Touched

The wide fit admits NB1 and the include policy in `src/r_api.jl`.
Ordinary grouped post-fit methods are in `src/r_api_nb_simulation.jl`.
The Gamma and negative-binomial samplers are in
`src/r_api_r_gamma_rng.jl`. Their provenance and parameter scales are
recorded in `docs/dev-log/decisions/2026-12-27-gllvm-r-gamma-stream.md`.

The oracle scripts are `tools/r_oracle/bridge_negative_binomial.R`
and `.jl`. The README, API reference, parity guide, CSV, acceptance
gates, check log, Ultra Plan, handoff and agent log record the change.

## 5. Checks Run

Both R builds used real JuliaCall for the complete and masked NB1 and
NB2 fixtures. The 40 corresponding R fixture files were identical.
All 248 fitted-route assertions passed. The kernel matched 38,080
seeded negative-binomial counts and all 160 following uniforms.
The 40,320 Gamma draws passed their numerical tolerance and all
160 following uniforms matched. The largest fitted rank difference
was 1.03e-14.

Both exact guide blocks ran and rendered in clean sessions. They
matched 480 simulation positions, 474 rank rows, labeled fitted means,
the link prediction table and Pearson residuals. The adjacent NB2
post-fit and masked Binomial suites passed 18 and 84 checks.

The strict local Julia site verified 35 source hashes, 39 pages and
25 navigation targets. The labeled link, simulation and residual
examples and the existing local R methods reference passed.

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The independent R fixture replays the draw from its fitted means and
dispersion. The kernel checks the subsequent random uniforms. The
masked fixture includes two missing responses and a wholly missing
unit. It verifies labeled finite fitted means at the retained units
and checks measured row identity in each rank scale.

## 7a. Issue Ledger

Twenty-four scoped cases bring the ledger to 698 across 119 of 284
keys. Both inventory deletion controls passed. Another 165 keys have
no scoped case. DS33 records the tested post-fit routes.

## 8. Consistency Audit

Response and Pearson residuals have the response-by-unit matrix
shape. The link prediction table has one row per response-unit
cell. The simulation-rank table returns the measured subset.
The guide names the ordinary Julia namespace and the R fitting verb.

## 9. What Did Not Go Smoothly

The first fixture launch stopped at a malformed error string before
precompilation. After the string was corrected, both R builds ran
the same fit and post-fit fixtures. The successful receipts come
from the corrected source.

## 10. Known Residuals

The checked methods cover ordinary one-axis grouped log-link fits
with no offset. Further designs, shared NB2 Laplace fits, fresh
units, and unconditional simulation need their own evidence.

The next Gamma probe found four distinct fitted shapes under the
pinned R warning about a shared shape. R pull request #2258 already
owns that admission and warning correction. The next paired Gamma
post-fit checks can use the retained response shapes. With 17-digit
inputs, the next ordinary Julia fit matched the retained shapes and
log likelihoods exactly on both fixtures.

## 11. Team Learning

A change from grouped shape to shared shape is a model change.
Compare fitted dispersion values before diagnosing a simulated
count difference. The DRM lane received the interleaved stream
and NB1 size calculation.

Memory receipt: D-392 and the GLLVM negative-binomial post-fit log.
Golden Set: both grouped count families, complete and masked cells,
a wholly unmeasured unit, and the Gamma–Poisson stream position.

## 12. Cross-Product Coverage

One-axis grouped NB1 and NB2 Julia-engine models on complete or
masked training data, with the checked fitting and post-fit calls.

`does NOT cover`

Shared NB2 dispersion, covariate and offset variants, new-data
simulation, other families, or full-inventory acceptance.
