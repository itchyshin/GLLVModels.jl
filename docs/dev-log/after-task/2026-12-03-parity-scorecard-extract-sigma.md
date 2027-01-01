# After-task: parity scorecard `ext_extract_Sigma` (PoissonFit)

**Date:** 2026-12-03  
**Branch:** `cursor/extract-sigma-poisson-4d96`  
**PR:** #1650  

## Goal

Clear `ERROR_JULIA` on scorecard row `ext_extract_Sigma` (MethodError on `extract_Sigma(::PoissonFit)`).

## Change

- `extract_Sigma` for `PoissonFit` / `BinomialFit` at latent scale (`link_residual = "auto"`).
- Cache `trait_mean_response` on `PoissonFit` at fit time for one-argument `extract_Sigma(f)` parity with gllvmTMB using in-model data.

## Tests

`julia --project=. --startup-file=no test/test_extractors.jl` — 120/120 pass.

## Rose

Julia-only; scorecard numeric pass requires re-run on branch `claude/parity-scorecard-1202` against this Julia build.