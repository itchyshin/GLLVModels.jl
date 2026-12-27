# After Task: G18-F1 Gaussian CV observed-cell refit

## Goal

Stop random-split Gaussian cross-validation from treating imputed holdouts as observed data, and fit each fold to the masked observed-cell likelihood.

## Implemented

`cv_gllvm` on a `:random` Gaussian fold now calls `_fit_gaussian_trait_intercepts` or `fit_gaussian_gllvm` with `mask = train_mask`. That fitter mean-imputes unobserved cells only as a warm start, then maximises the observed-cell marginal. Held-out cells and cells already missing in `Y` add nothing to the fold likelihood. Site and species splits are unchanged: they still drop whole columns or rows. The conditional score materialises observed responses as `Float64` so a `Union{Missing,Float64}` matrix does not reach the linear algebra.

## Mathematical Contract

For each site `s` with observed training index set `obs(s)`, the fold maximises

`log p(Y_train | θ) = Σ_s log N(y_obs(s), s; μ_obs(s), Λ_obs(s) Λ_obs(s)' + σ² I)`.

That is the closed-form Gaussian marginal on the observed cells (`_gaussian_data_nll` in `src/families/aghq_gaussian_fit.jl`). Cells outside `obs(s)` are not terms. This is the observed-cell likelihood the CCE-18 audit attributes to gllvmTMB `cv-internal.R` (fit `p(Y_train | θ)` with held-out cells masked).

## Files Changed

- `src/cv.jl` — random-split Gaussian fold uses the masked fit; docstring states that.
- `test/test_cv.jl` — G18-F1 regression test.
- `docs/dev-log/check-log.md` — this run's tallies.
- `docs/dev-log/after-task/2026-12-12-g18-f1-gaussian-cv-mask.md` — this report.

## Tests Added

One testset, `Gaussian random-split folds fit observed cells only (G18-F1)`, 38 assertions.

- No-`X` path with two originally missing cells: each fold fit matches `fit_gllvm` on that training mask, and the same masked fit is unchanged when the held-out entries are replaced by `1e6`.
- Fixed-effect `X`: each fold fit matches `fit_gaussian_gllvm` on that mask, and a second `cv_gllvm` with those held-out entries set to `-1e6` returns the same fold fit and the same holdout predictions.

Tests-of-the-tests clause: the test failed before the fix. On main `dc132ec95` it recorded 14 passed, 24 failed, 0 errored. The failures are the fold `logLik`, `σ_eps`, `β`, and `Λ` against the masked fit (example: one `X` fold had `σ_eps` 0.610 versus 0.351, and `logLik` −91.67 versus −36.95).

## Benchmark Numbers

N/A — no hot-path change. The random-split Gaussian fold now takes the existing masked Gaussian refit instead of a second closed-form fit on the imputed matrix. No separate timing benchmark was run. The CV files themselves stayed in the same range as main (the Gaussian `X` testset was 19.2s after, 19.4s before).

## R-Parity Verdict

Parity: not run. No live gllvmTMB comparison in this session. The Julia fold now optimises the observed-cell Gaussian marginal, which is the likelihood the audit says R fits. That is a mechanism match, not a numeric twin receipt.

## JET / Allocs / Aqua Verdicts

- JET: not run. CV-file scope only.
- Allocs: not run. No inner-loop rewrite.
- Aqua: not run. No export, dependency, or `Project.toml` change.

## Stale-wording scan

Not a full-repo scan. `cv_gllvm` is documented from its docstring (`docs/src/api.md` `@docs`). The docstring now says a `:random` Gaussian fold is the observed-cell fit. `docs/src/gllvmtmb-parity.md` already describes R's cell-wise CV as a masked refit and does not claim the old Julia imputation. README, CLAUDE.md, and AGENTS.md were not edited.

## Remaining risks

- Full `Pkg.test()` (Aqua/JET included) was not run.
- No numeric R-versus-Julia CV receipt. A random fold can still disagree with gllvmTMB for reasons other than this imputation bug (optimiser, intercept coding, split).
- A trait with no training cell in a random fold is now refused by the masked Gaussian fitter (`every trait requires observed Gaussian responses`). The previous imputation path filled that trait with zeros and continued.
- Putting extreme values into one fold's holdouts and re-running the whole CV makes the complementary fold train on those values. With trait intercepts and `missing` entries, that complementary fit can fail the Gaussian mode check. The regression test therefore checks the `1e6` invariance through the masked fit itself, and checks a second `cv_gllvm` only on the complete-data `X` path, where `-1e6` holdouts stayed finite.

## Rose verdict

Rose verdict: PASS WITH NOTES — CV files are green and the new test fails on main, but the full suite and a live R twin were not run.
