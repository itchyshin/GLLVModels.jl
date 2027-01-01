# After Task: binomial AGHQ fixed-effect priors

## Goal

Make fixed-effect priors work on an eligible binomial AGHQ fit, and pin that fit against gllvmTMB `main` under the same node count. Stacked on PR #1679. The parent Laplace pins stay as they are.

## Implemented

`fit_gllvm` with a binomial prior table and an eligible loadings-only `aghq` count fits the penalised Laplace start, then adds the same normal or Student-t penalty outside the quadrature. `loglik` is the unpenalised AGHQ marginal at that point. A request that would stay on Laplace (`aghq = 1`, `K = 0`, an unsupported link, or a declined automatic rule) throws. Other families still throw the previous AGHQ message. `confint` throws when `integration.penalised` is set. A finite loading ridge with AGHQ still throws, before a fit exists.

## Mathematical Contract

The latent integral does not depend on a fixed-effect prior, so the outer objective is the AGHQ negative log marginal plus `_gllv_cov_prior_nll` (normalising constant included). That is the same density gllvmTMB attaches with `dnorm` / `dt` outside the quadrature tape. The stored `loglik` subtracts the penalty back out. No new latent likelihood.

## Files Changed

- `src/families/aghq_binomial_fit.jl` — optional `prior_penalty` and `theta_init`; penalty outside `problem.objective`
- `src/families/fit_gllvm.jl` — binomial AGHQ dispatch for prior tables
- `src/confint_family.jl` — refuse `confint` on the penalised AGHQ fit
- `src/fixed_effect_priors.jl` — docstring
- `docs/src/api.md`, `docs/src/tutorial.md` — one sentence each
- `test/auto/test_fixed_effect_priors_aghq.jl`
- `test/fixtures/fixed_effect_priors/generate_fixed_effect_priors_aghq.R` and `aghq9_*`
- `test/fixtures/fixed_effect_priors/PROVENANCE.md`
- `news/aghq-fixed-effect-priors-1207.md`
- `docs/dev-log/check-log.md`

## Tests Added

`test/auto/test_fixed_effect_priors_aghq.jl` (17 assertions). The fixture pins traitb, traitc, unpenalised logLik, absolute loadings, fixed-effect SEs from the frozen-cache penalised Hessian, and the penalised objective. `confint` must throw. Normal `K = 0` with `aghq = 9`, and binomial `aghq = 1`, must throw.

## Benchmark Numbers

N/A. The new test fit took about 45 seconds on this VM (n = 60, p = 3, K = 1, k = 9, default multistart).

## R-Parity Verdict

gllvmTMB 0.9.1 git `79f276a56ed3c2c48fadc38c96e6e0feb514a668`, R 4.3.3, TMB 1.9.10, Matrix 1.6.5, Julia 1.10.14. Frozen `bink1_Y.csv`, `aghq = 9`, `aghq_ridge = Inf` (the package default `aghq_ridge = 2` is a separate loading penalty; Julia still refuses that combination). Comparator `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`.

- traitb abs 4.67e-6 (bound 7.69e-5); traitc abs 8.21e-6 (bound 7.24e-5)
- traita abs 5.43e-6, bound 3.02e-6, relative 2.69e-4. Not asserted
- logLik abs 5.55e-6
- abs loadings max abs 2.99e-5
- fixed-effect SE max abs 5.86e-6 (traitc)
- penalised objective abs 8.11e-10

Both sides report convergence (`R` code 0; Julia `reason = :converged`). The scorecard CSV is not edited.

## JET / Allocs / Aqua

Not run. Full `Pkg.test()` and `test/runtests.jl` were not run.

## Rose Audit Verdict

Rose verdict: PASS WITH NOTES — this is a Julia engine and fixture pin for one binomial AGHQ intercept prior, with the loading ridge off. It is not a scorecard promotion, not full-family parity, and not a calibrated interval. `traita` misses the scorecard bound and is not pinned. Laplace neighbour tests were unchanged (36 and 80 passed). Unpenalised public binomial AGHQ still passed (108).

## Remaining Risks

The `traita` gap is a default-stop difference on a coefficient of size 0.02 (SE about 0.31), not a dropped penalty: the penalised objectives agree to 8e-10. A future tighter shared stop could pin it. Do not loosen the comparator to hide it. The parent's unasserted `aghq_coef.csv` used `aghq_ridge = 2` and is a different estimator.

## Next Command

After #1679 merges, retarget this branch to `main` and rerun `test/auto/test_fixed_effect_priors_aghq.jl`.
