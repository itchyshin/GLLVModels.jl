# After task: column-coefficient fits with uncentred predictors

Date: 2026-12-31. Branch `claude/colcoef-uncentred`, from `main` at `ef86ee2704`.

## 1. Goal

`fit_gaussian_column_coef` returned a wrong maximum likelihood fit, with `converged = true`, when a predictor had a mean far
from zero. Found while preparing REML for the same fitter.

## 2. Cause

With `1 + x | trait`, the intercept and slope of a trait are correlated. If `x` is far from zero, that correlation is almost
exactly 1 or -1, and the search stalls. Predictors were scaled inside the fitter but not centred. Uncentred columns in
`fixed` alone do no harm.

## 3. What changed

- `src/column_coef.jl`: for a full covariance with an intercept, predictors are centred inside the fitter, and the covariance is
  mapped back. Models that depend on the origin of `x` (`||`, or no intercept) are not centred.
- `test/auto/test_column_coef_uncentred.jl` (new) and a news entry.

## 4. Checks

On one Mac, Julia 1.13.5, one thread, unless a line says otherwise.

- The new test had 127 failures of 251 before the fix, and passes after it (251).
- 20 simulated data sets, shifts of 10 to 2000, with and without a fixed slope. Before: at a shift of 300, 17 and 14 of 20 were
  wrong. After: none, within 1e-6.
- The other column-coefficient tests pass: parity with gllvmTMB 138, predictor units 98, start values 8, starts 5, line search 6.
- On Totoro, Julia 1.10 and 1.13 with bounds checks on, the new test and the same five test files pass, with the same counts.
- `test_news_fragments.jl` has one failure, from `main`: `news/aireml-contrast-closed-form-2172.md` has no final newline.
- The full suite was not run.

## 5. The same fault elsewhere, not fixed here

Simulated data, 4 traits, 20 groups of 5. A constant was added to the slope covariate, which does not change the first two models.
In the third, it was added to the fixed covariate.

| Fitter | Shift | Wrong fits | Of these, `converged = true` | Largest loss |
|:--|--:|--:|--:|--:|
| `fit_gaussian_random_slope` | 100 | 8 of 8 | 8 | 105 |
| `fit_gaussian_random_slope` | 300 | 8 of 8 | 8 | 116 |
| `fit_poisson_random_slope` | 100 | 3 of 3 | 2 | 18 |
| `fit_poisson_random_slope` | 300 | 3 of 3 | 0 | 21 |
| `fit_per_trait_random_slope_gaussian` | 100 | 8 of 8 | 0 | 0.1 |
| `fit_per_trait_random_slope_gaussian` | 300 | 8 of 8 | 0 | 1.4 |

At a shift of 10, all of them were right. Until this is fixed, centre the slope covariate before calling these fitters.
