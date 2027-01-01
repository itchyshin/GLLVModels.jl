# After-task: miss_miss_control per-trait disp_group on fit_gllvm_mi

Date: 2026-12-08. Lane 73, stacked draft on #1671. Branch `cursor/parity-1207n-disp-group-bb3c`, cut from parent head `61946336fb5d59a9fbfca427239e0c715b749493`.

> Note added when this was merged (2026-12-25). Main had meanwhile moved the default
> `fit_gllvm_mi` to the observed curvature. The separate grouped fitter described below was
> therefore not kept: the default and the grouped fit now share one body, one marginal, and
> the grouped fitters' own mode search. The shared baselines were removed from the fixtures.
> Statements below about a Fisher log-determinant on the default path describe the old code.

## Goal

Give `fit_gllvm_mi` gllvmTMB's per-trait dispersion for NB2, Gamma, and Beta, as an opt-in keyword, and pin coefficients, dispersions, Wald standard errors, and the Laplace logLik. The default one-dispersion fit stays the previous function.

## Implemented

`fit_gllvm_mi(..., disp_group=:shared)` returns before any new code and runs the historical body. Omitting the keyword is that same call. `:species` and a length-p integer vector go to `_fit_gllvm_mi_disp_group`. Poisson and Binomial reject any other value.

The grouped marginal uses the observed GLM weight in the Laplace log-det. The scalar path still uses its Fisher weight. Beta's grouped weight is analytic in the precision, so the log-det stays differentiable in φ. The docstring marks `disp_group` EXPERIMENTAL. No new export. Site-drop behaviour in the Gaussian parent path is untouched.

## Mathematical Contract

Laplace versus Laplace. Comparator `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`. Loadings are sign-aligned on trait 1 before the point comparison. Standard errors are square roots of the inverse observed Hessian of the same marginal, on the estimation scale (`log σ`, `log φ`). `σ_x = exp(0.5 * θ_logvar)`, so the log-sigma standard error is half the packed log-variance standard error.

## Files Changed

- `src/missing_predictor_poisson.jl`
- `test/auto/test_parity_miss_miss_control_disp_group.jl`
- `test/fixtures/parity_miss_miss_control_disp_group/` (generator, data, R estimates, shared baselines, PROVENANCE)
- `news/mi-disp-group-1649.md`
- `docs/dev-log/check-log.md`
- `AGENTS.md` phase-state bullet
- this report

## Tests Added

`test/auto/test_parity_miss_miss_control_disp_group.jl` (132 assertions). It compares the species fit to an independent gllvmTMB fit, checks that the omitted keyword and `:shared` match pre-change baselines bitwise, rejects a bad keyword and a Poisson `:species` request, and checks that an integer group vector ties the shared traits' dispersion. The new test would fail on parent head `61946336` because `disp_group` did not exist.

## Benchmark Numbers

Benchmarks: N/A. The new path is opt-in. The default body is the previous function, so there is no hot-path timing claim.

## R-Parity Verdict

Parity: within the scorecard comparator on every asserted quantity. R 4.3.3, gllvmTMB 0.9.1 git `79f276a56ed3c2c48fadc38c96e6e0feb514a668`, `TMB::openmp(1)`. Julia 1.10.14. GLLVModels 0.3.0. Seeds 1701 / 1702 / 1703, not redrawn.

Gamma, 25/25. Largest absolute difference `1.681e-5` (`phi.t2`). logLik absolute difference `2.670e-9`.

Beta, 25/25. Largest absolute difference `1.590e-5` (`phi.t2`). Largest standard-error absolute difference `1.346e-5` (`se.log_phi.t2`). logLik absolute difference `2.809e-11`.

NB2, 23/25 asserted. logLik absolute difference `2.968e-8`. Largest asserted absolute difference `2.572e-7` (`se.L.1`). `phi.t1` and `se.log_phi.t1` are not asserted (see DECISIONS in the PR body): Julia `7.898e13` versus R `1.113e8`, and log-scale standard errors `5.016e6` versus `5804`.

The default fit matches `*_shared_baseline.csv` with bitwise equality of the coefficients, the scalar dispersion, and the logLik.

## JET / Allocs / Aqua Verdicts

- JET: not run. Full `Pkg.test` was not run; the lane asked for the new file and the nearest neighbours.
- Allocs: not run. No claim on the inner-loop allocation count.
- Aqua: not run. No export and no `Project.toml` change.

## Checks Run

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4`.

- `include("test/auto/test_parity_miss_miss_control_disp_group.jl")`: 132 passed, 0 failed, 1m55s.
- Next process: `test_news_fragments.jl` 24 passed; `test_missing_predictor_dispersion.jl` 5 + 5 + 5 passed; `test_mi_fitter.jl` 5 passed.
- Next process: `test_parity_miss_miss_control.jl` 34 + 13; `test_parity_miss_miss_control_discrete.jl` 12 + 13; `test_parity_miss_miss_control_disp.jl` 65; `test_parity_miss_miss_control_response.jl` 36. 0 failed.

Full `julia --project=. test/runtests.jl` and `Pkg.test()` were not run.

## Consistency Audit

No README, CLAUDE.md, `docs/src/`, or capability-matrix edit. The keyword is marked EXPERIMENTAL in the docstring and in `news/mi-disp-group-1649.md`. `docs/src/api.md` lists symbol names only, and nothing new is exported. Historical after-task notes that say `fit_gllvm_mi` has one scalar dispersion stay as written. Stale-wording scan used for this slice: `rg "fit_gllvm_mi" README.md docs/src` (no README hit; `docs/src/api.md` lists the existing symbol). The scorecard CSV on `claude/parity-scorecard-1202` was not edited.

## GitHub Issue Maintenance

No issue opened or commented on. This is a stacked draft on #1671. The lane forbids comments on other PRs.

## What Did Not Go Smoothly

A Fisher log-det on the grouped path missed gllvmTMB's Gamma logLik by about 1.37. The observed-weight log-det matches TMB and the existing grouped fitters, and it is confined to the opt-in path. Beta's primal observed weight had been stripped of φ, so the gradient in the precisions was large even when the value matched; an analytic weight fixed that. NB2 trait 1 is at the Poisson ceiling on both sides and the two ceilings disagree. The comparator was not widened and seed 1701 was not redrawn. `graft` is not installed on this VM, so the source was read directly.

## Team Learning

The scalar `mi()` log-det and the grouped-family log-det are different on purpose. A new dispersion parameter has to stay inside the weight that enters the log-det, or L-BFGS sees a zero derivative and stops off the mode.

## Remaining risks

- Full suite, Aqua, and JET were not run.
- NB2 `phi.t1` and its log-scale standard error are unpinned.
- The scorecard CSV still says `MISSING_IN_JULIA` for this row until that branch is updated.
- An integer `disp_group` is the Julia `disp.group` contract. gllvmTMB has no matching shared-dispersion argument, so that vector form has no R pin.

## Rose verdict

Rose verdict: PASS WITH NOTES — nearest tests pass and the default path is bitwise unchanged; the full suite was not run, and NB2's boundary dispersion stays out of the assertions.
