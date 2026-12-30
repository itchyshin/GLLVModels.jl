# After Task: binomial and slope fixed_effect_priors

## Goal

Extend the `miss_fixed_effect_priors` pins on draft PR #1679: binomial `K = 0`, a fitted slope, and local posterior standard errors, against gllvmTMB 0.9.1 `main`.

## Implemented

`fixed_effect_priors` rows now also enter the existing Binomial Laplace prior table. `gllvm` translates the existing `fixed_effect_priors` and `control` keywords into that table, so `@formula(y ~ 1 + x)` can penalise a shared slope. Gaussian fits stay intercept-only at `K = 0`. `confint` on a penalised Binomial fit still throws. Tests compare coefficients, the unpenalised log-likelihood, and `sqrt(diag(inv(H)))` of the penalised objective with R's `vcov()` diagonal.

## Mathematical Contract

Binomial `K = 0` is the Bernoulli likelihood (logit or probit) plus `-log φ(β; mean, sd)`. A shared slope uses the same likelihood with `η = β + xγ`. The Gaussian standard errors are the inverse penalised Hessian of `_gllvm_gaussian_intercept_prior_objective` at the fitted `θ_packed`. These are local posterior standard deviations, the same curvature `vcov.gllvmTMB_multi` labels `local_approximate_posterior_curvature`.

## Files Changed

- `src/fixed_effect_priors.jl` — Binomial conversion; non-intercept names pass through
- `src/families/fit_gllvm.jl` — docstring for the wider route
- `src/formula.jl` — translate `fixed_effect_priors` / `control` before the existing prior branches
- `test/auto/test_fixed_effect_priors.jl` — binomial, slope, and SE pins
- `test/fixtures/fixed_effect_priors/` — extension generator and numeric outputs
- `docs/src/api.md` — experimental section
- `docs/dev-log/decisions/2026-12-06-fixed-effect-priors.md` — follow-up note, still not accepted
- `docs/dev-log/check-log.md` — this run's tally

## Tests Added

`test/auto/test_fixed_effect_priors.jl` (80 assertions) and the neighbor `test/auto/test_prior_table.jl` (85 assertions). Both passed, 0 failed.

## Benchmark Numbers

N/A. The new routes call the existing Binomial Laplace prior fitter and the existing Gaussian intercept objective.

## R-Parity Verdict

Parity on the new cells, under `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`. gllvmTMB 0.9.1 `79f276a`, R 4.3.3, TMB 1.9.10.

- Binomial logit `K = 0`: coef max abs `1.479e-5`, logLik abs `1.245e-5`, local SE max abs `4.773e-7`
- Binomial probit `K = 0`: coef max abs `1.713e-7`, logLik abs `5.654e-9`, local SE max abs `1.746e-9`
- Shared logit slope: coef max abs `7.098e-6`, logLik abs `3.588e-6`, local SE max abs `2.439e-7`
- Gaussian intercept local SE max abs `2.322e-9`

Gaussian `K > 0` and species-specific `trait:x` slopes are not pinned.

## Doc / API Cascade

No new export and no default change. `docs/src/api.md` and the `fit_gllvm` / `gllvmTMBcontrol` / `gllvm` docstrings describe the binomial and shared-slope route. `confint` is unchanged.

## Rose Audit

Not run. This follow-up does not promote a public capability row and does not edit the scorecard CSV.

## Final Status

Binomial `K = 0` (logit and probit), the shared binomial slope, and local posterior standard errors are pinned. Gaussian latent rank and species-specific slopes remain open.
