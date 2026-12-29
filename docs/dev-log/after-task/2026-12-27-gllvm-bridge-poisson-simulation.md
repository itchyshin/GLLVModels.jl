# Poisson simulation and rank residuals for the R Julia engine

## 1. Goal

Match the pinned R Julia engine's conditional draws and
simulation-rank residuals through ordinary Julia post-fit calls.

## 2. Implemented

The explicit `rule = :gllvmtmb_julia` uses the original count
matrix, fitted conditional rates, and optional training mask.
It returns labeled cell-by-draw simulations or a diagnostic
report with uniform or normal ranks. The simulation keeps
unmeasured positions. The rank report keeps the original
indices of measured cells.

## 3a. Decisions and Rejected Alternatives

Below rate 10 the seeded sampler inverts the Poisson cumulative
probability. At and above 10 it uses a normal proposal and
rejection steps. The implementation follows Ahrens and Dieter's
[Algorithm PD](https://doi.org/10.1145/355993.355997) and checks
draws and stream position against R 4.5.3.

The comparison assumes matched fitted unit order. The names in
the output are checked separately from the order used to draw.
Rank probabilities use a separate stream initialized with
`seed + 1`. The positional native Julia call is exercised in
the regression.

## 4. Files Touched

Ordinary dispatch is in `src/r_api.jl`, `src/r_api_diagnostics.jl`
and `src/r_api_poisson_simulation.jl`. The sampler is in
`src/r_api_r_poisson_rng.jl`. Shared stream and rank helpers are in
`src/r_api_response_kernel_simulate.jl` and
`src/r_api_wide_gaussian_simulation.jl`.

The paired scripts are `tools/r_oracle/bridge_poisson_simulation.R`
and `.jl`. `tools/r_oracle/bridge_postfit.jl` checks the
remaining unconditional Poisson refusal. The README, API and
parity guides link the example. The parity CSV, Unlazy gates,
check log, Ultra Plan, handoff and agent log record the result.

## 5. Checks Run

Both R builds fitted complete and masked data through real
JuliaCall, including a unit with no measured responses. The
kernel verified 25,920 exact counts, 256 subsequent uniforms
and two existing uniform streams. All 54 fitted-route checks
passed. The largest rank difference was 1.03e-14. Both exact
guide examples ran in fresh sessions and rendered. All 400 cell
keys matched for each output. Draws matched exactly and the
maximum rank difference was 9.99e-15.

The adjacent Gaussian, bridge and Poisson diagnostics suites
passed 54, 116 and 59 checks. The strict local Julia build
verified 30 source hashes, 39 pages, 25 navigation targets and
the new API link. The local R methods reference passed.

The R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`
and reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The paired fixture verifies both sides of the rate-10 switch,
output labels and cell keys, the mask, and first-draw identity
across one or three replicates. Selecting one response keeps
the same ranks as the corresponding rows of the full report.

## 7a. Issue Ledger

Four scoped cases bring the ledger to 655 across 118 of 284
keys. The export and S3 deletion controls passed. Another 166
keys have no scoped case. DS29 records the Poisson evidence.

## 8. Consistency Audit

The ordinary Julia methods expose the explicit R rule. The
pinned R rule refuses fresh data and unconditional draws on
this fit. Both forms of missing output agree after mapping
R `NA` to Julia `missing`.

## 9. What Did Not Go Smoothly

The first inversion pilot matched the low-rate counts. At
rates of 10 or higher, only 11 of 93 pilot draws matched
and the stream position differed. The production check tests
the two rate regimes in one interleaved stream.

## 10. Known Residuals

More Poisson designs and other simulation families need
paired evidence. The next grouped-binomial probe fit complete
data through JuliaCall and confirmed that ranks use successes.
With either a missing success count or a zero-trial cell, the
R adapter passed a missing trial count to the Julia integer
validator and the fit stopped. The broad inventory remains open.

## 11. Team Learning

Check the uniforms consumed after a sampler as well as its
draws. Equal count outputs alone can hide stream drift. The
DRM lane received the rate boundary and stream result.

Memory receipt: D-392 and the GLLVM Poisson simulation agent log.
Golden Set: complete and masked embedded Poisson, rates around
10, seeded streams, first-draw identity, and both rank scales.

## 12. Cross-Product Coverage

Complete and masked one-axis wide Poisson, with conditional
training draws and both rank-residual scales.

`does NOT cover`

Other families, fresh-data simulation, unconditional R
Julia-engine simulation, or final full-inventory acceptance.
