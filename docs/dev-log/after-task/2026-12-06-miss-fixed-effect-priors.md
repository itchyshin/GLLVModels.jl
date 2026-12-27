# After Task: Gaussian fixed_effect_priors

## Goal

Pin scorecard row `miss_fixed_effect_priors` for the Gaussian intercept-only route by matching gllvmTMB's `fixed_effect_priors` constructor and a penalised `gllvmTMBcontrol(fixed_effect_priors=)` fit.

## Implemented

`fixed_effect_priors` builds the same logit/probit latent-variance normal table as R and does not fit. `gllvmTMBcontrol` accepts only `fixed_effect_priors` and `priors`. A Gaussian `K = 0` fit converts finite-SD rows into the existing intercept prior table (`normal` and `student_t`); `Inf` drops a row; ridge throws on this slice. `logLik` stays the unpenalised Gaussian likelihood at the penalised point.

## Mathematical Contract

Constructor SD is `scale * sqrt(v + additional_variance)` with `v = π²/3` (logit) or `v = 1` (probit). The fit minimises the shared-sigma Gaussian ML negative log-likelihood, including `n * 0.5 * log(2π)`, plus `-log φ(β; mean, sd)` or the matching location-scale Student-t density. That is the same penalty gllvmTMB attaches with `dnorm` / `dt` (Kristensen et al. 2016 objective-penalty pattern; no new latent-variable likelihood).

## Files Changed

- `src/fixed_effect_priors.jl` — constructor, control, conversion into the existing prior table
- `src/GLLVModels.jl` — include and export
- `src/families/fit_gllvm.jl` — `control` / `fixed_effect_priors` keywords before the existing prior branch
- `test/auto/test_fixed_effect_priors.jl` — constructor, wrap, and R fixture comparator
- `test/fixtures/fixed_effect_priors/` — R generator, PROVENANCE, and numeric outputs
- `docs/src/api.md` — experimental section
- `docs/dev-log/decisions/2026-12-06-fixed-effect-priors.md` — recommendation, not accepted
- `docs/dev-log/check-log.md` — this run's tally

## Tests Added

`test/auto/test_fixed_effect_priors.jl` (54 assertions). The constructor checks the closed form and malformed input. The wrap checks agreement with `fit_gllvm(priors=)`, an `Inf` sd row, and a Student-t density. The fixture compares constructor SDs, coefficients, unpenalised logLik, and residual SD to gllvmTMB under `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`.

## Benchmark Numbers

N/A — no hot-path change. The Gaussian penalty is the existing intercept-only objective plus one scalar density.

## R-Parity Verdict

Parity: within the scorecard comparator on this cell. gllvmTMB 0.9.1 `79f276a`, R 4.3.3, seed 1206, `value ~ 0 + trait`, gaussian ML, prior `traitb ~ N(1, 0.35^2)`.

- constructor SD max abs 4.441e-15 (logit), 0 (probit)
- coef max abs 4.936e-8 (traitb), max rel 1.095e-7
- logLik abs 2.213e-7, rel 2.759e-9
- residual SD abs 1.272e-8, rel 2.155e-8

Standard errors were not compared. R convergence code was 0.

## JET / Allocs / Aqua Verdicts

- JET: not run — slice-local tests only
- Allocs: not run — no inner-loop change
- Aqua: not run — new exports; full `Pkg.test` not run

## Stale wording

Searched `fixed-effect prior` / `prior tables currently` under `src/` and `docs/src/`. The `fit_gllvm` docstring now describes the Gaussian intercept prior and the experimental control. Formula `gllvm()` still does not take `control`; that limit is stated in the decision note.

## Remaining risks

Binomial and latent-rank routes, ridge rows, formula control wiring, and the rest of `gllvmTMBcontrol` are not in this slice. The four exports are a recommendation, not an accepted stable API. The full suite was not run.

## Rose verdict

Rose verdict: PASS WITH NOTES — Gaussian constructor and intercept-only penalised fit match the fixture; binomial, latent rank, ridge, formula wiring, and the full suite remain open, and the export names are an unaccepted recommendation.
