# After Task: CensoredPoissonFit predict, fitted, residuals, simulate

## Goal

Give a converged `CensoredPoissonFit` the same post-fit surface as the other count families: `predict`, `fitted`, `residuals`, and `simulate` (refs #1534).

## Implemented

`CensoredPoissonFit` now has `getLV`, `predict`, `residuals`, and `simulate`. `fitted` already dispatched through `predict` on `AnyGllvmFit`. Response-scale predictions are `exp(η)`, the uncensored Poisson mean, matching gllvmTMB `censored_poisson()`. Dunn–Smyth residuals use the Poisson CDF on uncensored cells and `[F(C−1), 1]` on right-censored cells. `simulate` draws latent Poisson counts and, at the training site count, re-applies the stored censoring limits.

## Mathematical Contract

Uncensored cell: `log Poisson(y; μ)` with `μ = exp(η)`. Right-censored cell at `C`: `log P(Y ≥ C | μ) = logcdf(Gamma(C, 1), μ)`. Fitted mean is the uncensored process mean `μ`, not a censoring-adjusted expectation.

## Files Changed

- `src/postfit.jl` — `getLV` / `predict` / `residuals` for `CensoredPoissonFit`
- `src/simulate_fit.jl` — `simulate(::CensoredPoissonFit, n)`
- `src/extract_latent_scores.jl` — `CensoredPoissonFit` in `_PlainGllvmFit`
- `docs/src/response-families.md` — post-fit note
- `test/auto/test_issue_1534_censored_poisson_postfit.jl` — regression tests

## Tests Added

29 assertions in `test/auto/test_issue_1534_censored_poisson_postfit.jl`. They fail on the pre-change `MethodError`, compare uncensored predictions and residuals to `PoissonFit`, and reconstruct censored Dunn–Smyth residuals from the Poisson CDF interval.

## Benchmark Numbers

N/A — no hot-path change.

## R-Parity Verdict

Parity: N/A — change does not touch the likelihood. Semantics follow gllvmTMB `censored_poisson()` `fitted()` / `simulate()` / randomized-quantile residuals.

## JET / Allocs / Aqua Verdicts

- JET: not run — targeted family tests only, per the task instructions
- Allocs: not run
- Aqua: not run

## Checks Run

```
OPENBLAS_NUM_THREADS=1 julia --project=. test/auto/test_issue_1534_censored_poisson_postfit.jl
# 29 passed, 0 failed

OPENBLAS_NUM_THREADS=1 julia --project=. test/test_censored_poisson.jl
# 83 passed, 0 failed

OPENBLAS_NUM_THREADS=1 julia --project=. test/auto/test_censored_poisson_bootstrap_refused_1651.jl
# 20 passed, 0 failed
```

## Consistency Audit

`docs/src/response-families.md` now names the four post-fit methods. `docs/dev-log/check-log.md` and `AGENTS.md` were left unchanged, as instructed.

## GitHub Issue Maintenance

refs #1534. No issue comment posted.

## What Did Not Go Smoothly

`graft` was not on `PATH` in this environment, so context came from source and the issue repro.

## Team Learning

Censored-count post-fit needs the stored `Nc` design; treating recorded limits as exact counts would silently reuse the Poisson residual path.

## Remaining Risks

- This fit type still does not store a training `offset`; callers must pass `offset` again.
- `simulate(fit, n)` for `n` other than the training site count draws uncensored Poisson counts unless `N` is given.
- Bootstrap intervals remain refused.

## Known Limitations

Left-censoring and finite intervals remain unsupported. `simulate` returns capped counts, not a separate censor-flag matrix.

## Next Command

`OPENBLAS_NUM_THREADS=1 julia --project=. test/auto/test_issue_1534_censored_poisson_postfit.jl`

## Rose Verdict

Rose verdict: PASS WITH NOTES — targeted tests passed; full `Pkg.test()`, JET, and Documenter were not run, per the task instructions.
