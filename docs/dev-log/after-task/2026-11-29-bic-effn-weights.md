# BIC effective n for weighted Poisson (2026-11-29)

## Goal
Implement Shinichi's 2026-11-28 nobs/BIC ruling for weighted fits: `nobs` counts all response cells; `bic` uses effective `n` = cells with weight > 0 and the stored weighted objective.

## Change
- `src/postfit.jl`: `PoissonFit` `bic` methods; helpers `_observation_cell_mask`, `_bic_effective_weight_n`.
- `src/families/fit_gllvm.jl`: docstring note on weighted `bic` / `nobs`.
- `test/test_bic_effn_weights.jl` (wired in `test/runtests.jl`).

## Evidence
`main` ecff7fb5a probed: `nobs(fit,Y)=p·n` with zero-weight sites already; `bic` refused weighted fits.
Branch tests: `include(test/test_weights.jl)` 52/52; `include(test/test_bic_effn_weights.jl)` 12/12 (Julia 1.13.4).

## Issue / twin
refs #1538; twin BIC leg gllvmTMB #1905. Tag `cursor-cloud-1129`.