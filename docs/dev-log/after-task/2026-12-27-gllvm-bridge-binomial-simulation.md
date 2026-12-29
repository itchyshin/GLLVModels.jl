# Grouped binomial simulation and rank residuals for the R Julia engine

## 1. Goal

Match the pinned R Julia engine's conditional draws and simulation-rank
residuals on complete grouped binomial training data.

## 2. Implemented

Ordinary Julia `simulate` and `residuals` accept
`rule = :gllvmtmb_julia` for the checked Laplace fits. The Julia
fit takes the success matrix and trial counts on the public post-fit
calls. The simulation draws integer successes and the rank table
compares those counts with the observed successes.

The wide formula now accepts a named single-trial column beside a
grouped pair. The legacy bare-column formula gives the same fit and
conditional predictions.

## 3a. Decisions and Rejected Alternatives

The explicit seed selects the R 4.5.3 stream. The seeded sampler
inverts the cumulative probability below an effective mean of 30
and uses the published BTPE method above it. The pinned runtime's
integer squeeze and correction are recorded in the sampler decision
note. New representation options follow the existing count simulation
method. The positional Julia methods keep their tested behavior.

Seeded comparisons assume the same fitted unit order. The fixture
covers grouped and single-trial columns in one formula. It uses
the ordinary Julia quoted wide formula for logit and the matrix
formula entry to specify probit and complementary log-log links.

## 4. Files Touched

The explicit method and sampler are in `src/r_api_binomial_simulation.jl`
and `src/r_api_r_binomial_rng.jl`. The formula and includes are in
`src/r_api.jl`. Count argument checks are shared with the existing
Poisson method in `src/r_api_wide_gaussian_simulation.jl` and
`src/r_api_poisson_simulation.jl`.

Paired checks are in `tools/r_oracle/bridge_binomial_simulation.R`
and `.jl`. The README, API and parity guides show the two calls.
The sampler note, check log, parity CSV, Unlazy gates, Ultra Plan,
handoff and agent log record the scope and remaining cases.

## 5. Checks Run

Both R builds used real JuliaCall for complete grouped logit,
probit, and complementary log-log fits. The 13 paired R fixture
files were identical across the builds. All 73,440 kernel draws and
the 256 following uniforms matched R 4.5.3. The 117 fitted-route
checks passed. Seeded counts matched exactly and the largest rank
difference was 9.77e-15.

The clean R and Julia guide blocks ran and rendered. Both outputs
matched 400 cell keys, with exact counts and a largest rank
difference of 9.77e-15.

The adjacent Gaussian, Poisson, grouped-count and binomial-link
suites passed 1,023 checks. The strict local Julia site verified
32 source hashes, 39 pages and 25 navigation targets, including
the new API link. The existing local R methods reference passed.

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`
and reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

An additional eight assertions compared the missing-success and
zero-trial fits against native R/TMB. Both likelihood differences
were 1.02e-9. Native R kept cell 9 masked across three draws and
counted 399 measured cells.

## 6. Tests of the Tests

The grid tests both sides of the sampler threshold and the
32-bit integer limit. Its comparison checks stream position
after the draw sequence as well as the counts. The paired fits
check both rank scales, original row keys, seeded first-replicate
identity and selection after randomization.

## 7a. Issue Ledger

Nine cases bring the ledger to 664 across 118 of 284 pinned keys.
Both deletion controls passed. Another 166 keys have no scoped case.
DS30 covers the complete fits. DS31 records the missing and
zero-trial fit cases.

## 8. Consistency Audit

The examples use the ordinary Julia fitting and post-fit names.
The explicit sequence checks exercise labels, probabilities and
successful counts separately. The tested native positional
simulation and residuals return their existing response-by-unit form.

## 9. What Did Not Go Smoothly

The first sampler check drifted near the 32-bit trial limit.
Using the pinned runtime's signed arithmetic in the normal
squeeze restored both the draws and the subsequent uniforms.
The matched wide formula also uncovered a refused named
single-trial column. The legacy bare-column test covers the
same fitted model after that parser change.

## 10. Known Residuals

A missing success count or zero-trial cell fails fitting in the
checked R Julia engine because its trial validator receives a
missing value. The R post-fit accessor also requires positive,
finite trial counts. Keep the fit and post-fit routes open.

## 11. Team Learning

The fixture checks the count and probability scales separately.
A grouped binomial fitted probability can agree even when
simulations or ranks are on the wrong scale. The DRM lane received
the success-count and stream-position results.

Memory receipt: D-392 and the GLLVM grouped binomial simulation agent log.
Golden Set: complete grouped logit, probit and complementary log-log,
the mixed single-trial columns, both rank scales and the seeded stream.

## 12. Cross-Product Coverage

Complete one-axis wide Binomial Laplace fits with grouped and
single-trial responses, three links, and conditional training draws.

`does NOT cover`

Simulation for masked or zero-trial Julia-engine fits, fitted offsets, latent
predictors, fresh units, other response families, or the final
full-inventory acceptance.
