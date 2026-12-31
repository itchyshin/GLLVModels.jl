# After task: `reml = true` for groupings, per-trait slopes and column coefficients (#2172)

Date: 2026-12-31. Branch `claude/gaussian-aireml-groupings`, built on `claude/gaussian-aireml-models` (PR 4) at `a3fbb23363`.
PR 5 of the plan in `docs/dev-log/plans/2026-12-30-aireml-general.md`.

## 1. Goal

REML for Gaussian models written as a list of named random terms with one residual SD. It is experimental. Maximum
likelihood (ML) stays the default.

## 2. What changed

- `src/gaussian_reml_terms.jl` (new): one builder for the three models, and one exported result type, `GaussianREMLTermsFit`.
- `fit_gllvm` and `gllvm` with Gaussian `grouping` terms (without `phylo`), `fit_per_trait_random_slope_gaussian` and
  `fit_gaussian_column_coef` take `reml = true` and `algorithm = :ai_reml` (the default) or `:lbfgs`. Missing responses are allowed.
- `extract_Sigma`, `slope_sd_ci`, `column_coef`, `coef`, `vcov`, `confint`, `aic` and `bic` read the result. Functions that need
  an ML fit or one loadings matrix refuse it.
- `src/gaussian_reml_models.jl`: the readers now belong to an abstract type shared with `GaussianREMLModelFit`.
- The help pages, the news entry and the export list of the parity check are updated.

No code was copied from another package.

## 3. Extra starts

Independent slope variances and the residual variance can trade places in small datasets. On 1,400 small simulated datasets,
one start missed the best known maximum 7 times, 5 extra starts 3 times and 10 extra starts never. Per-trait slopes and `||`
column coefficients use 10. Groupings use 5 when a term has `unique = true` or when two or more terms are latent. Other models use one
start, plus one more when a variance is at zero.

## 4. Reviews and what was fixed

Four independent reviews: mathematics, code, help and use, and the tests themselves. None found a wrong estimate, standard error or
status. The mathematics review compared them with its own dense calculation. Fixed after the reviews:

- 17 of 22 deliberate faults passed the first test. After more tests, 23 of 28 are caught. Of the other five, one cannot change a
  result. For the other four no data were found that show an effect: the extra starts for `||` column coefficients, the `σ_eps`
  boundary label, the label of a latent term with one trait at zero, and the `fallback_used` flag.
- A latent term with as many loadings as traits lost its loadings and was labelled as unstructured.
- A trait without any data was refused in the column-coefficient model, where it does no harm.
- `extract_Sigma` of a column-coefficient fit now takes the same `part` as for ML and returns the names of the coefficients.
- Loadings functions and fit diagnostics gave internal errors. They now say that this result type is not supported.
- The new help section stood above the title of its page, and three help texts were too broad or missing.

## 5. Checks

On one Mac, Julia 1.13.5, one thread, unless a line says otherwise.

- New test: 505 of 505. The test of the PR 4 fitters: 573 of 573. The engine test: 285 of 285. All three, and five older test files
  of these fitters, also pass on Totoro on Julia 1.10 and 1.13.
- Log-likelihood, means and standard errors match a dense calculation that shares no code with the package.
- gllvmTMB 0.9.3 with `REML = TRUE`: 12 fits agree, log-likelihoods within 1e-6. They cover latent and unique, unstructured,
  independent and common terms on `unit`, `unit_obs`, `cluster` and `cluster2`, per-trait slopes, and column coefficients, with and
  without missing cells.
- `bench/gaussian_reml_terms/compare.jl`, 48 simulated fits: AI-REML and L-BFGS reach the same log-likelihood within 1e-6 every time.
- The help pages build.
- Full suite on Totoro, Julia 1.10 and 1.13: no failure from this branch. It ran commit `ab2d0f192f`, before the review fixes; the
  final code was then checked with the eight test files above. The failures are those listed for PR 4, all present on `main`:
  `test_news_fragments.jl:14` on both versions, and on 1.13 `test_spdekappa_1215.jl` lines 45, 47, 50 and 51,
  `test_bridge_gaussian_offset.jl:73` and `test_studentt_n_init_1153.jl` lines 112 and 113.

Median seconds per fit, compilation excluded:

| Traits | Units | Model | ML | AI-REML | L-BFGS REML |
|--:|--:|:--|--:|--:|--:|
| 4 | 20 | groupings | 0.678 | 0.215 | 0.399 |
| 4 | 20 | per-trait slopes | 0.024 | 0.079 | 0.134 |
| 4 | 20 | column coefficients | 0.002 | 0.002 | 0.007 |
| 6 | 40 | groupings | 3.003 | 1.407 | 2.380 |
| 6 | 40 | per-trait slopes | 0.065 | 0.284 | 0.482 |
| 6 | 40 | column coefficients | 0.006 | 0.005 | 0.014 |
| 10 | 60 | groupings | 17.328 | 34.143 | 47.192 |
| 10 | 60 | per-trait slopes | 0.278 | 1.155 | 1.602 |
| 10 | 60 | column coefficients | 0.015 | 0.015 | 0.042 |

## 6. Limits

- Large groupings are slow: one fit with 10 traits and 240 observations per trait took 49 seconds with the extra starts, and
  one with 600 observations took 338 seconds.
- A residual SD of about 1e-5 of the effects or less can end as `:failed` or `:no_maximum`.
- Standard errors are not given for a variance at zero, and none are given for a fit with status `:failed` or `:no_maximum`.
- A slope covariate has to be centred by the user where that is wanted: with independent intercepts and slopes, its origin is part
  of the model.

## 7. Not done

- Relatedness, coevolution and known sampling variances (PR 6), trees (PR 7), spatial and time-series models (PR 8).
- Aqua and JET were not run on their own. No Rose audit.
