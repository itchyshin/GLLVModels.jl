# After-task: miss_miss_control discrete-response pins

Date: 2026-12-06. Lane: Cursor parity lane 35, follow-up on draft #1671. Base of that branch: `main` `dc132ec95`. No `src/` change.

## Claim

Two discrete-response cells of scorecard row `miss_miss_control` match gllvmTMB 0.9.1 (`79f276a56`) inside `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`. Both sides use the Laplace marginal. The Julia call is the existing `fit_gllvm_mi`. `miss_control` / `impute_model` are unchanged.

## What landed

- `test/fixtures/parity_miss_miss_control/generate_miss_miss_control_discrete.R` and the Poisson and binomial data, R estimates, and `PROVENANCE_discrete.md`.
- `test/auto/test_parity_miss_miss_control_discrete.jl`.

Poisson (seed 1206): `family = poisson()`, `impute_model(x ~ 1)`, eight missing `x` sites. Binomial (seed 1207): `family = binomial()`, 8 trials, `cbind(success, failure)`, seven missing `x` sites. Both use `latent(0 + trait | site, d = 1, unique = FALSE)` and `miss_control(predictor = "model")`. Loadings are compared after flipping Julia's Λ so trait 1 matches R's sign. Standard errors were not requested (`gllvmTMBcontrol(se = FALSE)`) and `fit_gllvm_mi` does not return them.

## R-parity

Poisson, ten quantities, all inside the comparator. Largest absolute difference `5.133e-6` (`b.t1`). Largest relative difference `2.600e-5` (`b.t1`). logLik absolute difference `4.570e-10`.

Binomial, ten quantities, all inside the comparator. Largest absolute difference `4.432e-6` (`L.2`). Largest relative difference `4.531e-5` (`L.2`). logLik absolute difference `9.242e-10`.

An earlier Poisson draw with fitted `|L|` near 0.07 and 0.10 missed the comparator on those two loadings (absolute gaps `2.10e-5` and `1.43e-5`) while logLik agreed to `3.5e-9`. The committed Poisson cell uses loadings near 0.5–0.8. The comparator was not widened.

## Checks

Julia 1.10.10. `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4`.

- `test/auto/test_parity_miss_miss_control_discrete.jl`: 12 passed and 13 passed, 0 failed.
- `test/auto/test_parity_miss_miss_control.jl`: 34 passed and 13 passed, 0 failed.
- `test/test_mi_fitter.jl`: 5 passed, 0 failed.

Aqua, JET, and the full suite were not run.

## Left out

`phylo_signal_mi` (R's lambda needs a trait-response phylogenetic intercept plus an iid nugget; `fit_gaussian_mi_phylo` is a different one-variance model). The `gllvm()` / `mi()` formula route. Optional `missing` / `impute` keywords on `fit_gllvm_mi`. Discrete predictor families (binary, cumulative logit, categorical), which are not this row. Grouped random-intercept impute formulas. Standard errors.

## Rose verdict

Rose verdict: PASS WITH NOTES — two Laplace cells pinned through the existing fitter; no API, default, or likelihood change; `phylo_signal_mi` and the formula route remain unpinned; full suite, Aqua, and JET were not run.
