# After Task: K = 1, species-slope and loading-ridge fixed_effect_priors

## Goal

Move the `miss_fixed_effect_priors` row on draft PR #1679 toward MATCH: latent rank `K = 1` with priors, species-specific `trait:x` slopes, the loading ridge, and the AGHQ / REML variants, against gllvmTMB 0.9.1 `main`, using only the Julia fitters that already exist.

## Implemented

Tests and fixtures only. No `src/` change, no new export, no default change. The new pins call existing routes:

- Binomial `K = 1`: `fit_gllvm(...; family = Binomial(), K = 1, control = gllvmTMBcontrol(fixed_effect_priors = ...))`
- Binomial `K = 1` plus loading ridge: `fit_gllvm(...; priors = ...)` with a `fixef` row and a `ridge(1/0.8^2)` loading row
- Binomial species slopes: `fit_gllvm_cov` with a block-expanded `X`, `coefficient_names = ["traita:x", "traitb:x", "traitc:x"]`, and the table built from the `fixed_effect_priors` spec
- Gaussian `K = 1`, with and without species slopes: `fit_gaussian_sources` with one rank-one latent site source (`unique = false`) and the shared `priors` table

## Mathematical Contract

R's `latent(0 + trait | site, d = 1, unique = FALSE)` is the loadings-only GLLVM, `η = β + λ z`, `z ~ N(0, 1)`. For the Gaussian family it gives `Var(vec Y) = I ⊗ λλᵀ + σ²I`, the rank-one site source of `fit_gaussian_sources`. R's `loading_ridge = τ` is a `Normal(0, τ²)` prior on the free loadings. The Julia `ridge(λ)` row adds `λ/2 · ‖Λ‖²`, so `λ = 1/τ²` gives the same maximum a posteriori (MAP) point. Fixed-effect normal priors include their constants on both sides. Local standard errors are `sqrt(diag(inv(H)))` of the penalised objective on both sides; R labels them `local_approximate_posterior_curvature`.

## Files Changed

- `test/auto/test_fixed_effect_priors_k1.jl` — new pins (36 assertions)
- `test/fixtures/fixed_effect_priors/generate_fixed_effect_priors_k1.R` — generator
- `test/fixtures/fixed_effect_priors/{bink1,binridge,binsp,gk1,gsp,aghq}_*`, `refusal.csv` — numeric outputs
- `test/fixtures/fixed_effect_priors/PROVENANCE.md` — appended section

## Tests Added

`test/auto/test_fixed_effect_priors_k1.jl`: 36 passed, 0 failed. Neighbors rerun unchanged: `test_fixed_effect_priors.jl` 80/0, `test_prior_table.jl` 85/0, `test_prior_table_source_fit.jl` 30/0.

## Benchmark Numbers

N/A.

## R-Parity Verdict

Parity on every pinned cell under `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`. gllvmTMB 0.9.1 `79f276a`, R 4.3.3, TMB 1.9.10, Julia 1.10.

| Cell | coef max abs | logLik abs | local SE max abs | other |
| --- | --- | --- | --- | --- |
| Binomial logit K=1 | 5.088e-7 | 6.146e-7 | 1.584e-7 | abs(loading) 1.146e-6 |
| Binomial logit K=1 + loading ridge | 4.354e-6 | 1.514e-5 | 1.108e-6 | abs(loading) 8.756e-6 |
| Binomial logit species slopes K=0 | 8.556e-7 | 2.480e-7 | 1.041e-7 | |
| Gaussian K=1 | 5.566e-6 | 1.023e-5 | 7.810e-8 | sigma 3.225e-7, abs(loading) 4.181e-7 |
| Gaussian K=1 species slopes | 7.047e-6 | 1.633e-5 | 4.066e-7 | sigma 3.995e-7, abs(loading) 1.292e-6 |

The loading-ridge `traita` intercept is the closest call: difference 1.46e-6 against a limit of 1.67e-6. It comes from R's default `nlminb` stopping. With `optArgs = list(control = list(rel.tol = 1e-14, x.tol = 1e-12))`, R moves to within 5.3e-7 of Julia. The Julia point does not move between `g_tol = 1e-8` and `1e-10`.

REML and variational integration are refused by both engines (`gllvmTMB_fixed_prior_unsupported` in R; `ArgumentError` in Julia). AGHQ, coefficient ridge rows and Gaussian `K = 0` species slopes are fitted by R but refused by Julia. They are recorded as decisions on the PR, not pinned.

## Doc / API Cascade

None. No user-facing API changed.

## Rose Audit

Not run. The scorecard CSV is not edited and no capability row is promoted here.

## Final Status

K = 1 (Binomial and Gaussian), species slopes (Binomial K = 0, Gaussian K = 1), and the loading ridge are pinned. REML and VA are a matching refusal. AGHQ, coefficient ridge rows, and Gaussian K = 0 slopes remain Julia gaps.
