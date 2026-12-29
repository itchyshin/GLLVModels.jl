# Grouped Beta training predictions, simulation and covariance

## 1. Goal

Verify the ordinary grouped Beta Julia workflow against the pinned R Julia engine.

## 2. Implemented

The ordinary wide formula accepts the explicit include policy for unmeasured
Beta responses. The checked model uses a logit link, one latent axis and a
separate precision for each response.

The ordinary post-fit calls provide labeled fitted means and link predictions,
seeded conditional draws, response and Pearson residuals, and simulation-rank
residuals. The four R covariance and correlation spellings are available for
the checked fit, with the original response matrix supplied explicitly.

## 3a. Decisions and Rejected Alternatives

The conditional draw uses Beta shapes formed from the fitted mean and
response-specific precision. The R rule clips the probability inside the
unit interval for simulation. Predictions and Pearson residuals use the
unmodified fitted mean.

The covariance uses the fitted loading covariance and the Beta
link-residual diagonal. The correlation standardizes that total matrix.
Julia's native positional prediction and residual calls remain available.

## 4. Files Touched

The grouped fit and post-fit calls are in `src/r_api.jl` and
`src/r_api_grouped_simulation.jl`. The seeded sampler is in
`src/r_api_r_beta_rng.jl`. Its published algorithm and R reference are
recorded in `docs/dev-log/decisions/2026-12-27-gllvm-r-beta-stream.md`.
The paired checks are in `tools/r_oracle/bridge_beta.R` and `.jl`.
The README, Julia parity guide and API reference link the new example.

## 5. Checks Run

The R sampler fixture checks 62,720 fixed-parameter draws and 160 subsequent
uniforms across both Cheng branches and both shape orders. The grouped tests
use complete and masked data and actual JuliaCall on both R builds.
All 164 paired and 10 sampler assertions passed. The neighboring Gamma
and negative-binomial suites passed another 399 assertions. Independently
fitted native R/TMB agreed on measured counts and yielded log likelihoods
within 2.8e-9 of Julia on the two fixtures.

The exact guide blocks ran in fresh sessions and rendered locally.
They matched 720 labeled simulation positions and 714 measured rank rows.
The largest absolute differences were 5.56e-16 for draws, 1.03e-14 for
the ranks, 4.00e-15 for covariance and 3.89e-16 for correlation.

The local Julia site verified 36 source hashes, 39 HTML pages, and 25
navigation targets. The Beta guide and API links and the existing R
reference for all four covariance spellings passed.

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The fixed-parameter sampler check compares the random stream after the draw
sequence, which detects an extra or missing uniform even when a draw rounds
to an endpoint. The paired R check independently calls `rbeta` using the
fitted shapes. It checks one versus three simulations and preservation of
the caller's seed. The masked fixture includes a wholly unmeasured unit.

Both covariance spellings and both correlation spellings agree on the
original response axis order. The covariance standardizes to the reported
correlation. The single-tier fit returns no within-unit covariance.

## 7a. Issue Ledger

Twenty-four scoped cases bring the ledger to 734 cases across 123 of 284 keys.
The four residual covariance and correlation exports gained their first
tested cases. Both inventory deletion controls passed. Another
161 keys have no scoped case.

## 8. Consistency Audit

The guide uses `responses(...)`, `gllvmTMB()` in R and ordinary Julia
post-fit calls. The measured rank rows carry their original cell indices.
The covariance and correlation labels use response names on both axes.

## 9. What Did Not Go Smoothly

The first Beta pilot fitted one precision above 3e11. The paired fixture
uses a more balanced design and checks that all four fitted precisions
are between 1 and 30. The first test launch also caught a load-order
error in the private sampler. The sampler now follows the existing
Gamma helper's include-order pattern.

## 10. Known Residuals

Further Beta designs, fresh-data prediction, unconditional simulation,
and other covariance tiers need their own checks. A separate pinned R pilot
found that `extract_Sigma_B` returns the shared loading matrix and its
correlation under `Sigma_B` and `R_B`. On the masked Beta fit the largest
diagonal added by `extract_residual_cov` was 3.11. The historical
`extract_Sigma_W` returns `NULL` for this single-tier fit. Their Julia report
contracts remain open.

## 11. Team Learning

Test draws and the stream after them separately. For covariance,
compare the matrix definition and axis labels separately from the model fit.

Memory receipt: D-392 and the grouped Beta verification receipt.
Golden Set: both masks, two rank scales, two sampler branches, and the named
Beta covariance and correlation.

## 12. Cross-Product Coverage

Grouped Beta-logit Julia-engine fits with one latent axis on complete and
masked training data, plus the checked post-fit reports.

`does NOT cover`

Beta covariate or offset designs, unconditional or new-data simulation,
and historical covariance list reports.
