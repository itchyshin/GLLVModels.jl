# After Task: Binomial simulate reuses stored trials

## Goal

Stop `simulate` on a multi-trial `BinomialFit` from drawing `Binomial(1, μ)` when the caller omits `N`.

## Implemented

A Laplace or variational binomial fit now keeps the trial matrix it actually used (the supplied `N`, or the all-ones matrix when `N` was omitted) on `BinomialFit.trials`. Existing positional constructors still work and leave `trials` as `nothing`. `simulate(::BinomialFit, n)` without `N` reuses that matrix when `n` matches the training number of sites. All-ones trials, and a fit that did not retain trials, still simulate as Bernoulli draws, including at a new site count. A multi-trial fit simulated at a different `n` without `N` throws `ArgumentError`. An explicit `N` still overrides the stored matrix. AGHQ fits already kept trials in `integration.data.trials` and already refused a new site count; that path is unchanged. The Laplace-retention wrapper copies `trials` so an AGHQ request that falls back to Laplace does not drop them.

## Mathematical Contract

No change to the Laplace marginal. A parametric draw is

`Y_{ts} | z_s ~ Binomial(N_{ts}, g^{-1}(β_t + (Λ z_s)_t))`,

with `z_s ~ N(0, I_K)`. When the caller omits `N` and the site count is the training `n`, `N_{ts}` is the trial count the fit was trained with. That is the observation model `simulate` already used when `N` was passed explicitly.

## Files Changed

- `src/families/binomial.jl` — `trials` field, compatibility constructor, Laplace fit stores `N`.
- `src/families/variational_binomial.jl` — variational fit stores the same matrix.
- `src/families/aghq_binomial_fit.jl` — Laplace-retention wrapper keeps `trials`.
- `src/simulate_fit.jl` — omitted `N` reuses stored trials; docstring updated.
- `src/diagnostics.jl` — `predictive_check` docstring no longer says omitted `N` is Bernoulli for a multi-trial fit.
- `test/test_simulate.jl` — regression testset.
- `docs/src/tutorial.md` — training-design example omits `N`.
- `docs/dev-log/check-log.md` — this run's tallies.
- `AGENTS.md` — phase-state snapshot bullet.

## Tests Added

One testset, `Binomial multi-trial simulate reuses stored N`, in `test/test_simulate.jl` (8 assertions). It fails on unmodified main (counts never exceed 1; mean about 0.50 instead of 5; a new site count does not throw) and passes after the fix. That is the "failed before the fix" clause. The same testset also checks the new-site `ArgumentError`, an explicit `N` override, and a Bernoulli fit at a new site count.

## Benchmark Numbers

Benchmarks: N/A — no hot-path change. The fit stores one integer matrix once; `simulate` reads it.

## R-Parity Verdict

Parity: behavior aligned with the confirmed G11-F2 report (R `gllvmTMB` uses the fit's stored trial counts; Julia was substituting ones). No live RCall comparison was run in this session. This is not a Gaussian marginal, profile, or CI change.

## JET / Allocs / Aqua Verdicts

- JET: not run. The change is a stored matrix and a branch in `simulate`, not a new numeric kernel.
- Allocs: not run. Same reason.
- Aqua: not run. No `Project.toml`, export, or dependency change.

## Checks Run

Julia 1.10.14. `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1`.

Unmodified main `dc132ec95`, new `test/test_simulate.jl` only:

`10 passed, 3 failed, 0 errored`. Failures: `maximum(Ys) > 1` evaluated `1 > 1`; `mean(Ys) ≈ 5.0` evaluated `0.504 ≈ 5.0`; `simulate(fit, n + 3)` threw nothing.

Same file on the branch: `13 passed, 0 failed, 0 errored`.

Simulate and binomial test files (25 files listed in the session runner) on main code, before the fix: `1445 passed, 0 failed, 1 errored, 1 broken`. The error is `test/test_cv_species_binomial_trials.jl` unable to load test-only `StableRNGs` under `--project=.`. That file alone on main with `StableRNGs` on `LOAD_PATH`: `3 passed, 0 failed`. Corrected before tally: `1448 passed, 0 failed, 0 errored, 1 broken`.

Same 25 files after the fix, with `StableRNGs` visible: `1456 passed, 0 failed, 0 errored, 1 broken`.

The broken test is the pre-existing `@test_broken` in `test/test_second_order_betabinomial_shared_ci.jl` (1 before and after).

`test/test_docstring_postfit_mask_offset_750.jl` after reattaching the docstring to `simulate(::BinomialFit)`: `139 passed, 0 failed`.

`test/test_saturation_health.jl`: `17 passed, 0 failed`.

Full `Pkg.test()` was not run.

## Consistency Audit

Searched `Binomial needs N`, `all-ones / Bernoulli`, and `must be passed as N` under `src/` and `docs/`. Remaining hits are fit-time or CI `N` defaults (still all-ones when the caller omits `N` at fit time), not the simulate default this change replaces. `docs/src/tutorial.md` training-design example now omits `N`. README, CLAUDE.md, and `docs/PERF-plus-design.md` were not edited; they do not state this simulate default.

## GitHub Issue Maintenance

No issue action. The task is a draft PR for the named G11-F2 audit finding. No human was mentioned, assigned, or asked for review.

## What Did Not Go Smoothly

The first docstring placement sat on the helper, so `simulate(::BinomialFit)` lost its docstring and `test_docstring_postfit_mask_offset_750.jl` failed (`0 == 1` keys). Moving the helper above the docstring fixed it (139 passed). `test_cv_species_binomial_trials.jl` cannot load under `--project=.` alone because `StableRNGs` lives in `test/Project.toml`; the real count is the separate 3-pass run.

## Team Learning

A docstring must stay immediately above the method it documents; a helper inserted between them silently rebinds it.

## Remaining Risks

- Full `Pkg.test()`, JET, and Aqua were not run.
- No live R session confirmed the draw against `gllvmTMB` in this run; the Julia side now follows the audit's statement of R's stored-trial rule.
- `simulate(::GllvmCovFit, X)` still uses all-ones when `N` is omitted. That fit type is not a `BinomialFit` and was outside G11-F2.
- An AGHQ fit leaves `trials === nothing` and keeps trials on `integration.data.trials`. `simulate` for that fit still uses the integration data.

## Known Limitations

Omitting `N` reuses the training trial matrix only when the requested site count equals the training number of sites, or when the stored trials are all ones (Bernoulli). A new design with a different number of sites still needs an explicit `N`. A `BinomialFit` built with an older positional constructor has `trials === nothing` and still simulates as Bernoulli.

## Next Command

`julia --project=. -e 'using Pkg; Pkg.test()'` on a machine that can afford the full suite, including Aqua and JET.

## Rose Verdict

Rose verdict: PASS WITH NOTES — focused simulate/binomial files pass, including the regression that failed on main; full suite, JET, Aqua, and a live R draw were not run, and covariate-fit `simulate` is unchanged.
