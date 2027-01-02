# After Task: CensoredPoissonFit simulate

## Goal

Add `simulate` for `CensoredPoissonFit` and keep the censoring limits when the requested site count differs from the training count (refs #1534). `predict` and `fitted` stay as they are on `main`.

## Implemented

`simulate(::CensoredPoissonFit, n)` draws latent Poisson counts and records a count at or above the censoring limit as that limit. A scalar limit, or a per-trait limit, is reused at any `n`. Mixed per-site limits are reused at the training site count and refused with an `ArgumentError` at any other `n` unless `N` is given. Main already provides `getLV`, `predict`, `fitted`, and `residuals` for this fit type; this change does not alter those methods.

## Mathematical Contract

Uncensored draw: `Y ~ Poisson(μ)` with `μ = exp(η)`. Right-censored recording: if the latent count is at least `C`, the returned value is `C`.

## Files Changed

- `src/simulate_fit.jl` — `simulate(::CensoredPoissonFit, n)` and limit recovery
- `docs/src/response-families.md` — simulate note
- `news/censored-poisson-simulate-1534.md` — news fragment
- `test/auto/test_censored_poisson_simulate_1534.jl` — regression tests

## Tests Added

Assertions in `test/auto/test_censored_poisson_simulate_1534.jl`. They fail on the pre-change `MethodError`, check that a different `n` stays censored, refuse unmapped per-site limits, and check rng reproducibility.

## Benchmark Numbers

N/A — no hot-path change.

## R-Parity Verdict

Parity: N/A — change does not touch the likelihood.

## JET / Allocs / Aqua Verdicts

- JET: not run — targeted family tests only, per the task instructions
- Allocs: not run
- Aqua: not run

## Checks Run

```
OPENBLAS_NUM_THREADS=1 julia --project=. test/auto/test_censored_poisson_simulate_1534.jl
# 37 passed, 0 failed

OPENBLAS_NUM_THREADS=1 julia --project=. test/test_censored_poisson.jl
# 83 passed, 0 failed

OPENBLAS_NUM_THREADS=1 julia --project=. test/auto/test_censored_poisson_bootstrap_refused_1651.jl
# 20 passed, 0 failed

OPENBLAS_NUM_THREADS=1 julia --project=. test/auto/test_censored_tweedie_postfit_1139.jl
# CensoredPoissonFit: getLV, predict, residuals — 443 passed, 0 failed
# TweediePerTraitPowerFit: getLV, predict, residuals — 314 passed, 0 failed

OPENBLAS_NUM_THREADS=1 julia --project=. test/auto/test_structured_censored_poisson_rank.jl
# 94 passed, 0 failed

OPENBLAS_NUM_THREADS=1 julia --project=. test/auto/test_news_fragments.jl
# 5279 passed, 0 failed

OPENBLAS_NUM_THREADS=1 julia --project=. test/test_cov_1125y12_censored_poisson.jl
# 17 passed, 0 failed
```

Full `Pkg.test()` was not run, per the task instructions.

## Consistency Audit

`docs/src/response-families.md` names `simulate`. `docs/dev-log/check-log.md` and `AGENTS.md` were left unchanged, as instructed.

## GitHub Issue Maintenance

refs #1534. The issue stays open: `predict` and `fitted` were left as on `main`, and the owner will decide later which mean `predict` should return.

## What Did Not Go Smoothly

The branch conflicted with `main`, which had already added `predict`, `fitted`, and `residuals`. Those branch copies were dropped.

## Team Learning

Censoring limits for `simulate` have to be recovered from `Nc`; reusing the training matrix by column index fails as soon as `n` changes.

## Remaining Risks

- A trait with no censored training cell stays uncensored unless the fit has one shared scalar limit.
- Bootstrap intervals remain refused.

## Known Limitations

Left-censoring and finite intervals remain unsupported. `simulate` returns capped counts, not a separate censor-flag matrix.

## Next Command

`OPENBLAS_NUM_THREADS=1 julia --project=. test/auto/test_censored_poisson_simulate_1534.jl`

## Rose Verdict

Rose verdict: PASS WITH NOTES — targeted tests only; full `Pkg.test()`, JET, and Documenter were not run, per the task instructions.
