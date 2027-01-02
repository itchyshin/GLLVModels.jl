# After task: `reml = true` in six Gaussian fitters (#2172)

Date: 2026-12-31. Branch `claude/gaussian-aireml-models`, from `main` at `b81ec9c103`, merged with `main` at `ef86ee2704`.
PR 4 of the plan in `docs/dev-log/plans/2026-12-30-aireml-general.md`.

## 1. Goal

The first fitters that use the AI-REML search of PR 3. `reml = true` is experimental. Maximum likelihood (ML) stays the
default, and only exactly Gaussian models are included.

## 2. What changed

- `src/gaussian_reml_models.jl` (new): the REML fits and their result type `GaussianREMLModelFit`, which is exported.
- `fit_gaussian_pervar_gllvm`, `fit_latent_unique_unit_gaussian`, `fit_dep_gllvm(Y, unit)`, `fit_indep_gllvm(Y, unit)` and
  `fit_twolevel_gaussian` take `reml = true` and `algorithm = :ai_reml` (the default) or `:lbfgs`.
- `fit_gaussian_gllvm(Y; K, X, reml = true)` returns a `GaussianREMLFit`. All six fitters allow missing responses.
- `src/gaussian_reml_engine.jl`: the search can use extra starts (section 3).
- Functions that need an ML fit, and options that have no REML version, now refuse `reml = true` with a message.
- `aic` and `bic` of a REML fit warn: compare only fits with the same mean model and the same observed cells.
- The help pages, the news entry, the capability table and the export list of the parity check are updated.

No code was copied from another package.

## 3. Extra starts

Models with loadings and per-trait variances can have several maxima. On 720 simulated datasets, one start missed the best
known maximum 28 times, 5 extra starts 8 times, 10 extra starts 7 times and 20 extra starts twice. The fitters use 5.
So about 1 fit in 100 can still stop at a poorer maximum.

## 4. Reviews and what was fixed

Three independent reviews: mathematics, code and tests, and help and use. None found an error in the estimates or standard
errors. The mathematics review compared them with its own dense calculation. Fixed after the reviews:

- No test failed when the extra starts were switched off. Two datasets now test them.
- `g_tol` was ignored with missing cells. It is now refused.
- `iterations` did not limit the extra starts. It now does.
- `n_units` counted units without data.
- A second check of these fixes found that `n_units` was still wrong for `fit_gaussian_pervar_gllvm`, and that the test missed
  three faults (below). Both are fixed.
- With `fit_dep_gllvm`, `boundary` did not name the trait whose variance is zero. With `fixed_residual_sd`, the label said zero
  when the variance was at the fixed value.
- Wrong shapes of `X` in `fit_gaussian_gllvm`, and wrappers that pass `reml = true` on, gave unclear errors.

## 5. Checks

On one Mac, Julia 1.13.5, one thread, unless a line says otherwise.

- New test: 573 of 573, on the branch merged with `main`. The engine test: 285 of 285.
- Log-likelihood, means and standard errors match a dense calculation that shares no code with the package. The balanced fit
  matches the ANOVA estimates.
- gllvmTMB 0.9.3 with `REML = TRUE`: 16 fits agree, log-likelihoods within 1.1e-8 and covariances within 6.5e-6.
- Deliberate faults, one at a time, with a run without a fault as the control: 12 on the
  final code or the version just before it, and the test fails for each. Three of them were missed at first, so tests were added.
  The first review tried 10 others on the first version, and those were caught too.
- The help pages build, before the last fixes from the code review. The export check
  (`tools/true_parity_c6_classify.jl --check`) passes after its list was refreshed.
- `bench/gaussian_reml_models/compare.jl` on Totoro, Julia 1.10, 441 simulated fits: AI-REML ended more than 1e-4 below L-BFGS
  once and above it once, both two-level fits with 4 traits. It needed L-BFGS once.
- Full suite on Totoro: no failure from this branch. It ran commit `3c27ac6def` (merged with `main` at `ef86ee2704`), in eight parts on
  each Julia version, before the last small fixes. The final versions of the new test and the engine test were then run on both
  versions and pass (573 and 285). Failures in the suite:
  - Both versions: `test_news_fragments.jl:14`. `news/aireml-contrast-closed-form-2172.md` has no final newline on `main`.
  - Julia 1.13 only: `test_spdekappa_1215.jl` lines 45, 47, 50 and 51, and `test_bridge_gaussian_offset.jl:73`. These fail on
    `main` too.
  - Julia 1.13 only: `test_studentt_n_init_1153.jl` lines 112 and 113. This was new, so it was run alone on `main` at
    `ef86ee2704` and on this branch. Both fail with `--check-bounds=auto` and both pass with `--check-bounds=yes`.

Median seconds per fit, compilation excluded:

| Traits | Fitter | Fits | ML | AI-REML | L-BFGS REML |
|--:|:--|--:|--:|--:|--:|
| 4 | `dep` | 31 | 0.025 | 0.016 | 0.025 |
| 4 | `indep` | 31 | 0.003 | 0.003 | 0.006 |
| 4 | `latent_unique` | 31 | 0.013 | 0.071 | 0.130 |
| 4 | `pervar` | 33 | 0.009 | 0.133 | 0.246 |
| 4 | `twolevel` | 31 | 0.461 | 0.181 | 0.311 |
| 6 | `dep` | 29 | 0.396 | 0.071 | 0.206 |
| 6 | `indep` | 29 | 0.018 | 0.010 | 0.021 |
| 6 | `latent_unique` | 31 | 0.133 | 0.376 | 0.645 |
| 6 | `pervar` | 31 | 0.030 | 0.317 | 2.882 |
| 6 | `twolevel` | 29 | 4.105 | 0.813 | 1.706 |
| 10 | `dep` | 27 | 3.481 | 1.089 | 1.406 |
| 10 | `indep` | 26 | 0.163 | 0.057 | 0.123 |
| 10 | `latent_unique` | 28 | 1.041 | 4.217 | 3.265 |
| 10 | `pervar` | 28 | 0.001 | 2.817 | 1.785 |
| 10 | `twolevel` | 26 | 6.207 | 5.047 | 9.015 |

REML is slower than ML for `latent_unique` and `pervar`, in part because of the extra starts. At 10 traits, L-BFGS was also
faster than AI-REML for these two.

## 6. Limits

- Standard errors are not given for a variance at zero, and none are given for a fit with status `:failed` or
  `:no_maximum`.
- A model with loadings only and repeated units has no Julia fitter, so three gllvmTMB fits were not compared.
- A missing-cell fit of `fit_gaussian_gllvm` at a zero variance still reports `converged = true`, as before.
- Penalties, loading constraints and weights are refused with `reml = true`.

## 7. Not done

- Groupings, slopes, relatedness, trees, spatial and time-series models: PR 5 to 8.
- Aqua and JET were not run on their own. No Rose audit.
