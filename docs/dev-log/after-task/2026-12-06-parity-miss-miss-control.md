# After-task: miss_miss_control Gaussian front end

Date: 2026-12-06. Lane: Cursor parity lane 28. Base: `main` `dc132ec95`.

## Claim

`miss_control` and `impute_model` are an experimental front end over the existing Gaussian `fit_gaussian_mi_fiml`. A small jointly Gaussian fit with one missing predictor and one auxiliary covariate matches gllvmTMB 0.9.1 (`79f276a56`) inside `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`.

## What landed

- `src/miss_control.jl`: constructors. Exact strings only (`drop`/`include`, `fail`/`model`, `engine = "laplace"`). `estimator` is refused. `impute_model` accepts a Gaussian two-sided formula.
- `fit_gaussian_mi_fiml` gains optional `missing` and `impute`. Omitting both leaves the historical call unchanged. The numerical body is unchanged.
- Pin: `test/fixtures/parity_miss_miss_control/` (R generator, data, R estimates, PROVENANCE) and `test/auto/test_parity_miss_miss_control.jl`.
- Docs: docstrings, `docs/src/api.md` `@docs` entries, news fragment `news/miss-miss-control-1649.md`.

## R-parity

Both sides are the exact Gaussian marginal (gllvmTMB Laplace is exact on this jointly Gaussian cell). Seed 1205, n = 40, p = 3, K = 1, `unique = FALSE`, eight missing `x` sites. Loadings are compared after flipping Julia's Λ so trait 1 matches R's sign. Largest absolute difference is `1.350e-6` (`a.t1`). Largest relative difference is `4.025e-6` (`mu_x`). logLik absolute difference is `4.113e-10`. All twelve quantities pass the scorecard comparator. Standard errors are not returned by `fit_gaussian_mi_fiml` and are not pinned.

## Checks

Julia 1.10.10. `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4`.

- `test/auto/test_parity_miss_miss_control.jl`: 34 passed + 13 passed, 0 failed.
- `test/auto/test_news_fragments.jl`: 13 passed, 0 failed.
- `test/test_missing_predictor_fiml.jl`: 9 passed and 60 passed, 0 failed.
- `test/test_missing_predictor_z.jl`: 6 passed, 0 failed.

Aqua, JET, and the full suite were not run. There is no API-stability test in this repository.

## Left out of this slice

`phylo_signal_mi`; binomial, cumulative-logit, and categorical impute families; grouped random-intercept and phylogenetic impute formulas; wiring `mi()` through `gllvm()` / `@formula`; a separate `response = "drop"` versus `"include"` path for `predict_missing`; standard errors.

## Rose verdict

Rose verdict: PASS WITH NOTES — Gaussian front end and one numeric pin only; discrete, grouped, and phylogenetic predictor models remain absent; full suite, Aqua, and JET were not run.
