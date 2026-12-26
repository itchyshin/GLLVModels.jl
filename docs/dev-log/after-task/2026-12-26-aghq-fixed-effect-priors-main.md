# After Task: binomial AGHQ fixed-effect priors on main

## Goal

Port the eligible binomial AGHQ coefficient-prior route from stacked draft PR #1697 onto current `main`, as a clean replacement that GitHub can merge without retargeting the stacked PR.

## Implemented

`fit_gllvm` with a binomial prior table and an eligible loadings-only `aghq` count fits the penalised Laplace start, then adds the same normal or Student-t penalty outside the quadrature. `loglik` is the unpenalised AGHQ marginal at that point. The stored training offset on `BinomialFit` is unchanged. The rank-two logit multistart branch stays in place and receives the prior-penalised objective. A request that would stay on Laplace (`aghq = 1`, `K = 0`, an unsupported link, or a declined automatic rule) throws. Other families still throw the previous AGHQ message. `confint` throws when `integration.penalised` is set. A finite loading ridge with AGHQ still throws, and the refusal names the prior table.

## Mathematical Contract

The latent integral does not depend on a fixed-effect prior, so the outer objective is the AGHQ negative log marginal plus `_gllv_cov_prior_nll` (normalising constant included). That is the same density gllvmTMB attaches with `dnorm` / `dt` outside the quadrature tape. The stored `loglik` subtracts the penalty back out. No new latent likelihood.

## Files Changed

- `src/families/aghq_binomial_fit.jl` — optional `prior_penalty` and `theta_init`; penalty outside the quadrature; unpenalised `loglik`; stored offset kept
- `src/families/aghq_binomial_gradient.jl` — logit-2 multistart accepts the prior-penalised objective
- `src/families/fit_gllvm.jl` — binomial `K >= 1` prior tables with an eligible `aghq` request use that path
- `src/confint_family.jl` — refuse `confint` on the penalised AGHQ fit
- `src/fixed_effect_priors.jl` — docstring and family-route message
- `docs/src/api.md`, `docs/src/tutorial.md` — one sentence each
- `test/auto/test_fixed_effect_priors_aghq.jl`
- `test/fixtures/fixed_effect_priors/generate_fixed_effect_priors_aghq.R` and `aghq9_*`
- `test/fixtures/fixed_effect_priors/PROVENANCE.md`
- `news/aghq-fixed-effect-priors-1226.md`

## Tests Added

`test/auto/test_fixed_effect_priors_aghq.jl`. The fixture pins traitb, traitc, unpenalised logLik, absolute loadings, fixed-effect SEs from the frozen-cache penalised Hessian, and the penalised objective. `confint` must throw. Normal `K = 0` with `aghq = 9`, and binomial `aghq = 1`, must throw.

## Benchmark Numbers

N/A — no hot-path change on the unpenalised AGHQ route. The new penalty is an outer scalar added after the site integrals.

## R-Parity Verdict

Parity: N/A for a live R refit on this VM. The Julia test reads the frozen `aghq9_*` fixtures generated against gllvmTMB 0.9.1 git `79f276a56ed3c2c48fadc38c96e6e0feb514a668` with `aghq = 9` and `aghq_ridge = Inf`. Comparator `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`. `traita` is not asserted.

## JET / Allocs / Aqua Verdicts

- JET: not run — targeted tests only, as requested
- Allocs: not run — targeted tests only
- Aqua: not run — no export or Project.toml change

## Checks Run

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, Julia 1.10.14, one process at a time:

- `julia --project=. --startup-file=no -e 'include("test/auto/test_fixed_effect_priors_aghq.jl")'`: 17 passed, 0 failed (fixture 14, refusal 3)
- `julia --project=. --startup-file=no -e 'include("test/test_aghq_binomial.jl")'`: 88 passed, 0 failed (78 + 10)
- `julia --project=. --startup-file=no -e 'include("test/test_aghq_public_binomial.jl")'`: 113 passed, 0 failed (108 + 5)
- `julia --project=. --startup-file=no -e 'include("test/auto/test_aghq_fit_keeps_offset_f808.jl")'`: 15 passed, 0 failed

Full `Pkg.test()` and `test/runtests.jl` were not run.

## Consistency Audit

User-facing prior-route sentences in `docs/src/api.md`, `docs/src/tutorial.md`, `src/fixed_effect_priors.jl`, and the `fit_gllvm` docstring now mention eligible binomial AGHQ. `docs/dev-log/check-log.md`, `.github/`, `AGENTS.md`, and `test/runtests.jl` were left untouched, as requested.

## GitHub Issue Maintenance

Replacement draft for stacked PR #1697. That PR is left open. No issue was closed.

## What Did Not Go Smoothly

`main` has moved since the stacked branch: the binomial AGHQ fitter now keeps a rank-two logit multistart and a stored training offset. The port keeps both and recomputes unpenalised `loglik` after the penalised solve.

## Team Learning

A stacked AGHQ patch cannot be applied verbatim onto later `main`; the current outer-solver branch and fit-object fields have to stay in the replacement.

## Remaining Risks

- Full `Pkg.test()`, JET, and Aqua were not run.
- `traita` remains unasserted, matching the stacked PR.
- Finite loading ridge with AGHQ remains refused.

## Known Limitations

This slice covers eligible loadings-only binomial AGHQ intercept priors. It does not enable `aghq_ridge`, Gaussian AGHQ priors, or calibrated intervals on a penalised fit.

## Next Command

`OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no -e 'include("test/auto/test_fixed_effect_priors_aghq.jl")'`

## Rose Verdict

Rose verdict: PASS WITH NOTES — targeted tests only; `traita` unasserted; finite loading ridge with AGHQ stays refused.
