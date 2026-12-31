# After task: random-coefficient fits with covariates far from zero

Date: 2026-12-31. Branch `claude/colcoef-uncentred`, from `main` at `ef86ee2704`.

## 1. Goal

`fit_gaussian_column_coef` returned a wrong maximum likelihood fit, with `converged = true`, when a predictor had a mean far
from zero. This was found while preparing REML for the same fitter. The random-slope fitters turned out to have the same fault.

## 2. Cause

With a random intercept and a random slope that may be correlated, a covariate far from zero makes the two almost perfectly
correlated, and the search stalls. In the random-slope fitters the units mattered as well: the starting values are SDs of the
coefficients, so with very small or large covariates they lie on a flat part of the likelihood.

## 3. What changed

- `src/fit_random_effects.jl`: new internal function `_slope_basis`, which scales the columns of a random-effect design, and centres
  them when that does not change the model. It is used by `fit_gaussian_random_slope`, `fit_poisson_random_slope`,
  `fit_gaussian_column_coef` and `slope_sd_ci` of a Gaussian random-slope fit.
- Centring needs a constant column and a full covariance. A diagonal covariance (`||`), or a design without an intercept,
  depends on the origin of `x`, so those are only scaled.
- `src/per_trait_random_slope.jl`: the fixed covariates `X` are centred and scaled for the search and for the intervals. `Z` is not.
- `σ_b_init` is now the starting SD of a coefficient of the scaled columns. For a standardised covariate nothing changes.
- Two new test files and two news entries.

## 4. Before and after

Simulated data. "Wrong" means more than 1e-3 below the same model fitted to a standardised covariate (1e-6 for the column
coefficients).

| Fitter | Covariate | Wrong before | Of these, `converged = true` | Largest loss | Wrong after |
|:--|:--|--:|--:|--:|--:|
| `fit_gaussian_column_coef` | `x + 300` | 17 of 20 | 17 | 84 | 0 |
| `fit_gaussian_random_slope` | `x + 100` | 8 of 8 | 8 | 105 | 0 |
| `fit_gaussian_random_slope` | `2000 + 10x` | 8 of 8 | 8 | 113 | 0 |
| `fit_gaussian_random_slope` | `x / 10000` | 7 of 8 | 7 | 93 | 0 |
| `fit_poisson_random_slope` | `x + 100` | 3 of 3 | 2 | 18 | 0 |
| `fit_poisson_random_slope` | `2000 + 10x` | 3 of 3 | 3 | 21 | 0 |
| `fit_poisson_random_slope` | `x / 10000` | 1 of 3 | 1 | 8 | 0 |

`fit_per_trait_random_slope_gaussian` with 100 or 300 added to a fixed covariate lost 0.1 to 1.4 units in 8 of 8 fits, all with
`converged = false`. The new test covers it.

## 5. Checks

- `test/auto/test_column_coef_uncentred.jl`: 127 of 251 fail before the fix, all pass after.
- `test/auto/test_random_slope_origin_units.jl`: 119 of 199 fail before the fix, all pass after.
- On Totoro, 22 test files that use these fitters pass on Julia 1.10 and 1.13 with bounds checks on, the two new ones among them.
- `test_news_fragments.jl` has one failure, from `main`: `news/aireml-contrast-closed-form-2172.md` does not end with one newline.
- Full suite on Totoro at `d593f9b2ee`, Julia 1.10 and 1.13: no failure from this branch. All failures are also on `main`: the
  news-file check above, and on 1.13 `test_spdekappa_1215.jl` lines 45, 47, 50 and 51, `test_bridge_gaussian_offset.jl:73` and
  `test_studentt_n_init_1153.jl` lines 112 and 113.

## 6. Not covered

- Other fitters that take covariates only as fixed effects were not checked for this fault.
- Pull request 2282 edits the two random-slope fitters as well. The second one to merge will need a small conflict settled.
