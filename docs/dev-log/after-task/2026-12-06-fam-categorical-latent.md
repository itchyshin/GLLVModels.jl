# After Task: fam_categorical_latent

## Goal

Fit one unordered categorical response with a single latent factor (d = 1, Laplace) and match gllvmTMB on one small simulated dataset: log-likelihood under the same integration rule, fixed effects, and loadings up to sign.

## Implemented

`fit_multinomial_gllvm_latent` fits `η₁ ≡ 0`, `η_k = β_k + λ_k u` for the `K−1` non-baseline categories, with one `u ~ N(0, 1)` shared by observations that have the same site id. The marginal is the one-dimensional Laplace approximation TMB uses (the Gaussian constants cancel). The fixed-effect route `fit_multinomial_gllvm` / `fit_gllvm(...; family = Multinomial())` still refuses `K`. This is a categorical response. It does not cover miss_categorical (#1681, `fit_mi_discrete_gllvm`, a categorical predictor with missing values).

## Mathematical Contract

Baseline-category softmax as in `docs/dev-log/decisions/2026-08-18-multinomial-identity.md`, plus the `K−1` contrast loadings that note deferred. Laplace marginal per site: `g(û) − ½ log(−g''(û))`, with `g(u) = Σ log softmax(y | β + λ u) − ½ u²` and `g'' ≤ −1` (Kristensen et al. 2016; the same cancellation as `laplace_loglik_site`). No residual contrast variance.

## Files Changed

- `src/families/multinomial_latent.jl`: experimental likelihood and fitter.
- `src/GLLVModels.jl`: include and exports.
- `src/families/multinomial.jl`, `src/families/fit_gllvm.jl`: refusal messages point at the new fitter; the locked substring stays.
- `test/test_fam_categorical_latent.jl`, `test/runtests.jl`.
- `test/fixtures/fam_categorical_latent/`: `generate.R`, `data.csv`, `estimates.csv`, `PROVENANCE.txt`.
- `docs/src/response-families.md`, `docs/src/api.md`.
- `docs/dev-log/check-log.md`, `docs/dev-log/decisions/2026-12-06-fam-categorical-latent.md`, `AGENTS.md` phase snapshot, this report.

## Tests Added

`test/test_fam_categorical_latent.jl` (18 assertions). It compares the Laplace likelihood to the fixed-effect softmax at `λ = 0` (independent calculation), checks a global sign flip, checks malformed `K` / `num_lv` / `K = 2`, and compares logLik, intercepts, and sign-aligned loadings to the R fixture under the scorecard comparator.

## Benchmark Numbers

N/A — no hot-path change. The new fitter is a small-data LBFGS loop (12 iterations on the fixture) and is not on the Gaussian or sparse-phylo path.

## R-Parity Verdict

Parity: within the scorecard tolerance `|a−b| ≤ 1e-6 + 1e-4·max(|a|,|b|)` on one cell (seed 1206, 80 sites × 8 replicates, K = 3, d = 1, `unique = FALSE`). Not machine precision on the parameters. Not ADEMP. Not a confidence-interval claim.

At R's `(β, λ)`, Julia Laplace logLik absolute difference `3.070e-12`. Independent Julia fit: logLik abs `6.276e-11` (rel `9.63e-14`); `β` abs `1.144e-6` and `5.202e-8`; sign factor `+1`, `λ` abs `4.190e-7` and `7.287e-7`.

## JET / Allocs / Aqua Verdicts

- JET: not run. The change is a new Optim/ForwardDiff fitter, not a type-stability pass on an existing hot path.
- Allocs: not run. Same reason.
- Aqua: not run. No `Project.toml` change. New exports are documented.

## Checks Run

Julia 1.10.14, GLLVModels 0.3.0, base `dc132ec95`.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4 \
julia --project=. --startup-file=no -e 'include("test/test_fam_categorical_latent.jl"); include("test/test_multinomial.jl"); include("test/test_multinomial_separation.jl"); include("test/test_k_argument_check.jl")'
```

fam_categorical_latent 18 passed; multinomial family 41 passed; multinomial separation 51 passed; K argument check 37 passed. Total 147 passed, 0 failed, 0 errored.

R: 4.3.3, gllvmTMB 0.9.1, RemoteSha `79f276a56ed3c2c48fadc38c96e6e0feb514a668`, `TMB::openmp(1)`. `Pkg.test()`, Documenter, JET, and Aqua were not run.

## Consistency Audit

`rg "no latent variables|fixed-effects softmax only" docs/src README.md` after the edit: the response-families page now scopes "no latent variables" to the `Multinomial()` / `fit_gllvm` route and points at `fit_multinomial_gllvm_latent`. README has no multinomial latent claim. `docs/design/capability-status.md` and `docs/dev-log/core070/family-route-contract.md` still describe latent multinomial as a gap; they were left unchanged so this cell does not promote the ledger. CLAUDE.md status was not edited.

## GitHub Issue Maintenance

No issue opened or commented. The scorecard issue #1649 is referenced from the draft PR only. #1681 was not touched.

## What Did Not Go Smoothly

A single categorical draw per site is not identified: intercepts and loadings trade off. The cell that matches R uses eight replicates per site. The Laplace approximation and TMB agree at R's parameters to about `3e-12`; the optimiser agreement is inside the scorecard band, with the largest gap on `beta_cat2` (`1.144e-6`).

## Team Learning

When an existing test locks a refusal message, a new model needs a new entry point. Changing `K = 1` on `fit_gllvm` would have rewritten those tests.

## Remaining Risks

- One simulated cell only. No ADEMP recovery, no confidence intervals, no predict/simulate for the latent fit.
- `fit_gllvm` and `fit_multinomial_gllvm` still refuse a latent dimension. Routing `K = 1` there is a recommendation, not a change.
- The capability ledger and the family-route contract still list latent multinomial as a gap.
- Covariates, `d > 1`, residual contrast variance (`unique = TRUE`), mixed-family partners, and phylo/spatial structure are absent.
- JET, Aqua, and the full suite were not run.
- This row does not cover miss_categorical or draft #1681.

## Known Limitations

No covariate slopes. `K` must be 1. Logit link only. Every non-baseline category must be observed. Loadings are oriented so the first nonzero entry is ≥ 0. One observation per site is a valid call and is weakly identified. `categorical()` and `fit_mi_discrete_gllvm` are a different feature.

## Next Command

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4 \
julia --project=. --startup-file=no -e 'include("test/test_fam_categorical_latent.jl")'
```

Full `Pkg.test()` was not run.

## Rose Verdict

Rose verdict: PASS WITH NOTES — one Laplace cell matches the scorecard comparator; the ledger stays missing, `fit_gllvm` still refuses `K`, and this does not cover #1681.
