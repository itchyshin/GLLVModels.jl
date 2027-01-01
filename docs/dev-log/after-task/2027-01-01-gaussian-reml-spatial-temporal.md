# After task: `reml = true` for spatial fields and time series (#2172)

Date: 2027-01-01. Branch `claude/gaussian-aireml-spatial`, built on `claude/gaussian-aireml-trees` (PR 7) at `75457c12ad`.
PR 8 of the plan in `docs/dev-log/plans/2026-12-30-aireml-general.md`.

## 1. Goal

REML for Gaussian spatial mesh models and time-series models. It is experimental. Maximum likelihood (ML) stays the
default.

## 2. What changed

- `fit_spde_gaussian`, `spatial_indep`, `spatial_scalar`, `fit_spde_latent_gllvm` (Gaussian), `spatial_latent`,
  `spatial_dep` and `fit_temporal_gllvm` take `reml = true` and `algorithm`.
- The result is a `GaussianREMLTermsFit` with model `:spatial` or `:temporal`. A new last field, `relation`, holds the
  range parameter, AR1 correlation or OU rate. A new status is `:flat`.
- Missing responses are allowed. `fit_spde_gaussian`, `spatial_indep` and `spatial_scalar` gained a `mask` keyword for
  REML. ML refuses it in `fit_spde_gaussian`.
- ML-only keywords set together with `reml = true`, non-Gaussian families and ML readers give an `ArgumentError`.
- The search over the one number of the relatedness is in `src/gaussian_reml_profile.jl`, and the wiring to the public
  fitters in `src/gaussian_reml_relation.jl`.

No new exported names. The three hash-locked files are unchanged.

## 3. Method

- The terms share a relatedness matrix that depends on one number: log range parameter, atanh of the AR1 correlation, or
  log OU rate. For each value the existing AI-REML or L-BFGS search fits the other parameters. A grid and then Newton
  steps find the number. The plan had put it inside the engine. It was kept outside so that the edge rules and the
  rotation for complete data could be used unchanged.
- Standard errors allow for the estimation of this number.
- Under REML, `phi = tanh(theta)`. ML uses `(1 - 1e-6) tanh(theta)`.
- Where the temporal fitter fixes the residual SD by its per-row rule, REML takes it as a known variance.

## 4. Reviews and what was fixed

- While the fitters were being connected, one AR1 latent and unique data set ended as `:failed`, although a maximum
  existed. The search kept bounds from an earlier, different maximum. Fixed in `908e07b287`.
- A deliberate fault that dropped the range from `boundary` passed the tests. A test was added.

- An independent review of the search at `2704618b9a` compared about 1,840 random fits with a dense calculation of its
  own. The likelihood, its gradient and the standard errors were right. It found eight faults in the search and the engine:
  1. The search could keep a zero field or a worse maximum, and report it as converged (up to 1.03 in log-likelihood).
     Every grid point is now also fitted from scratch.
  2. Data with a small residual variance could end as `:failed`. Repaired in part: see section 6.
  3. With a dense relatedness matrix that is slightly indefinite, the gradient and the value used different matrices. This
     came with PR 8 and reached REML fits of earlier PRs. Both now use the same matrix.
  4. The sign of an AR1 correlation was reported when the data cannot tell it. The fit now has the status `:flat`, with
     `"sign of AR1"` in `boundary`.
  5. An eigenvalue routine could stop with an error. Another method is tried.
  6. AR1 with very large gaps was refused. Gaps up to 1,000,000 now work.
  7. An answer at an end of the range could be called `:flat`.
  8. A model without fixed effects stopped with an error in the rotation.
- Over the reviewer's 1,560 random data sets, failed fits fell from 13 to 3, fits that stopped with an error from 3 to 0,
  and fits more than 0.001 short of the best answer from 17 to 3. No fit that was right got worse by more than 1.2e-4. Those
  nine small changes have missing cells and sit at an end of the range, which now depends on the observed occasions only.

A review of the fitters at `0fd3f37aa4` found no wrong number in a converged fit, and nine smaller faults. All nine were
repaired:

1. An interior fit with no limit to the range, correlation or rate on one side now warns.
2. REML refuses the per-row fixed `sigma_eps` when it exceeds 0.2 times the SD of the residuals from the means.
3. `extract_ordination(fit, Y)` refuses by name, for both REML result types. It was an ambiguity error.
4. The docstring of `vcov_β` says what uncertainty it includes.
5. `NaN` or `nothing` in the temporal response says to use `missing`. A wrong response name says so.
6. `NaN` or `Inf` in a covariate is refused by name. Dependence caused by missing responses mentions the missing rows.
7. A response that the means fit exactly is refused.
8. The least-squares means are taken out before the search, so large means cost no precision.
9. `algorithm` as a string, a `mask` that is not Boolean, `reml` that is not Boolean, `aicc` and extra keywords of
   `confint` now give clear errors. The `spatial_scalar` docstring mentions REML.

A last check of the repairs at `274ca45def` used 600 new random data sets. None was short by more than 0.001, and none
stopped with an error. It found four small points. Three were repaired in `971d1fb61c`: blocks of very different size in a
slightly indefinite matrix, edge names lost beside `"sign of AR1"`, and the standard error of `phi` for extreme gaps. The
fourth is in section 6.

## 5. Checks

On one Mac, Julia 1.13.5, after the core repairs and the repairs of section 4.

- At `971d1fb61c`, `test_gaussian_reml_spatial.jl` 237, `test_gaussian_reml_temporal.jl` 207, `test_gaussian_reml_profile.jl` 340 and
  `test_gaussian_reml_general.jl` 709 pass. The public fits are compared with
  dense restricted likelihoods written in the test files, which use no package likelihood code. The temporal file
  includes a fit with all composed terms together. The new tests for the repairs fail on the source before them.
- 62 test files pass at `971d1fb61c`: all `test_gaussian_reml_*.jl`, `test_coevolution_reml.jl` and the test files with spatial, spde
  or temporal in their names. They were run in one process.
- ML: 60 fits of the touched fitters give identical printed results before (`75457c12ad`) and after. The numeric,
  string and symbol fields of each result were compared, not nested objects.
- `Test.detect_ambiguities` reports nothing.
- 16 deliberate faults in the wiring, one at a time, at `274ca45def`. All make a test fail. In an earlier round one of
  them passed, and a test was added.
- The help pages build without errors, and the examples on them run.
- gllvmTMB 0.9.3, compared by the reviewer and not stored as a test: three spatial models with `REML = TRUE` agree to about
  1e-9 in log-likelihood. It refuses REML with temporal terms, so the restricted likelihood was derived from its ML
  objective; four temporal models agree within 2e-8. No comparison with DRModels.jl.

Full suite on Totoro at `971d1fb61c`, Julia 1.10 and 1.13, 8 parts each: 12 of 16 parts pass. The four others fail only in
files that failed in the same way in the suite of PR 7: `test_news_fragments.jl:14` (both versions), and on Julia 1.13
`test_spdekappa_1215.jl:45,47,50,51`, `test_studentt_n_init_1153.jl:112,113` and `test_bridge_gaussian_offset.jl:73`. Later
commits change only text. An earlier run at `c841221b0e` found a method ambiguity in `extract_ordination`, which was
repaired in `ebe6dcc834`.

`test/parity` (needs R) and the GitHub checks have not been run.

Seconds through the public fitters, median of 3 after a warm-up, one BLAS thread, on a busy Mac (load 37 to 71), at
`c841221b0e`. Every fit ended `:interior`. The values marked * are single runs. Script: `.gllvm-pr8-work/timings.jl`
(outside the repository).

| Model | ML | AI-REML | L-BFGS REML |
|:--|--:|--:|--:|
| spatial, 1 trait, 100 sites | 0.082 | 0.086 | 0.11 |
| spatial, 1 trait, 1,000 sites | 0.09 | 5.5 | 5.7 |
| `spatial_indep`, 3 traits, 200 sites | 0.44 | 0.28 | 0.71 |
| the same, 10% missing | - | 4.9 | 14 |
| AR1 indep, 50 series, 20 times, 3 traits | 4.2 | 9.0 | 140* |
| the same, 10% missing | - | 8.6 | 130* |

## 6. Limits

- Experimental. The best of several maxima is kept. A better one between grid points can be missed.
- Standard errors are checked less tightly in the tests than estimates (relative tolerance 0.02).
- A residual variance below about 1e-10 of the variance of a row is refused by the engine. Near that limit a fit can end
  as `:failed` although a maximum exists (3 of the 1,560 data sets, 2 of the 600 new ones). A lower limit made the value
  inaccurate, so it was kept.
- Two of the 1,560 data sets ended as `:interior` at a maximum 0.003 and 0.005 below the best one, which is very narrow.
- When the first answer is poor and the search moves from `phi` to `-phi`, it can end as `:failed`. This was seen only when
  the reviewer forced a poor first answer.
- REML uses a dense matrix over sites or occasions. With 1,000 sites it took about 60 times as long as ML. More than 1,000
  sites were not tried.
- Missing cells make fits slower, because the rotation for complete data cannot be used.
- The range, `phi` or the OU rate can end at a limit of the search. It then has no standard error.
- In small composed temporal fits a variance per trait at the unit level was often estimated at zero. Five of five
  simulated data sets with a latent unit term did this.
- With a real difference between series and no term for it, a temporal latent fit ran to `phi` of about 0.9999.
- The result type has no prediction, forecast or profile for REML fits.

## 7. Found, not changed

- The internal latent fitter with a known sampling covariance (`_fit_gaussian_known_v_latent`, an earlier PR) fixes
  `sigma_eps` at `1e-3 sd(y)` by the same rule. With one trait mean 10,000 above the others, both ML and REML returned
  zero loadings and variances on one simulated data set. ML reported `converged = true`, REML `false`. The grouped REML
  fitters estimate the residual SD and do not have this rule.
- `spatial_indep` with ML and a `missing` cell stops with a `MethodError`, not a clear message.

## 8. Not done

- No REML for non-Gaussian families.
- No row mask for the long-format temporal fitter. Missing responses go in as `missing`.
- Temporal sources paired with other sources are not available for ML either.
- Aqua and JET were not run on their own. No Rose audit.
