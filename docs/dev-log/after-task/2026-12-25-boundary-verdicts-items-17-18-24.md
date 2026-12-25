# After task: boundary verdicts and Beta mode starts (items 17, 18 and 24)

Date: 2026-12-25. Refs #2019, #2020, #2046, #2103, #2134. Decision D-388.

## The rulings

- Item 18: "no extra variation" is not a converged answer. Flag the boundary and blank that standard error; keep everything else.
- Item 17, for issue 2103: add starts only after a negative weight.
- Item 24: accept a residual SD of exactly 0 and say so in the docs.

## What changed from the pull requests

- 2019, known-V meta-analysis: `converged = false`, one warning, and `NaN` for `se_log_sigma` and `se_sigma2` only. `beta`, `se_beta`, `sigma2` and `loglik` are kept. The limit is relative to the smallest eigenvalue of `V` when that is above 1 (`1e-8 * max(1, eigmin(V))`). The fixed limit of the pull request missed every zero once `V` was near 1e6.
- 2020, the five covariate-route fitters: the flag was there, but the Wald interval of `r` was not blanked. It now is, for `r` only, in `confint_constrained`, `confint_speciescov`, `confint_fourthcorner` and `confint` of the two row-effect fits.
- 2046, ZINB, ZINB with covariates and hurdle NB2: a size above 1e6 is flagged by its value as well as by its curvature. `confint` blanks `r` only, by the same rule as the fitter.
- Bootstrap refits: a refit whose only fault is a flat `r` still counts for every other term. Without this, `converged = false` would have thrown away most refits near the Poisson limit.
- 2134, Beta missing predictor: see `2026-12-24-beta-missing-predictor-mode-starts-2103.md`.
- Item 24, the calls after the fit only: `predict_missing` and `imputed` accept `σ_eps = 0`. A singular site covariance is still an error.

## Existing tests changed

- `test/test_twopart_input_check.jl` and `test/test_offset.jl`: NB2 fits to Poisson counts now expect `converged = false`.
- `test/auto/test_cov_scale_speciescov_zib_1214.jl`: the same for the NB2 fits to Poisson counts, in every unit of `X`.
- `test/test_confint_bootstrap_verdict_zi.jl`, `_hurdle_delta.jl` and `_rest.jl` required that no refit carries the boundary flag. The ZINB, hurdle NB2 and random row-effect refits now do.
- `test/test_missing_predictor_multi.jl`: the two-mode site expects the higher mode.

## Evidence

Totoro, Julia 1.10.12 and 1.13.1, one thread, `--check-bounds=yes`.

- 300 simulated meta-analyses without extra variation per setting, at six scales of `V`: `sigma2` ended at zero in 196 (10 studies) and 174 (40 studies) at every scale, and the relative limit found exactly those. `se_beta` was finite in all of them.
- Three stored flat NB2 fits (`r` = 295, 247 and 1398): only `r` is blanked. For ZINB and hurdle NB the other standard errors are within 1% of those of the matching Poisson fit.
- 143 test files, each in its own process on both versions: the new and changed tests, the files that name a changed function, `test_diagnostics.jl`, `test_postfit_tables.jl` and the news check. All pass on 1.13.1. On 1.10.12 one file fails, `test/auto/test_parity_predict_missing_imputed.jl` lines 357 and 358, and the same two lines fail on the base commit `a53f03564`.
- `docs/make.jl` builds on Julia 1.10.12 without deploying.

The full suite, JET and Aqua were not run.

## Limits

- `fit_nb_gllvm`, the grouped and the truncated NB2 fits still only warn when `r` is above 1e6. `fit_gllvm_cov`, `fit_rrr` and the quadratic NB2 fit do not flag it. The rulings did not name them.
- A size below 1e6 whose Hessian cannot be computed is not flagged.
- The known-V search stops at a heterogeneity SD of about 148, so effects in very small units can hit that upper limit. This was so before.
- A Beta site with two modes whose weights stay positive keeps the first mode.
- The curvature check adds one finite-difference Hessian to each converged two-part NB2 fit.
- Item 24 is not finished. `fit_gaussian_mi_fiml` returns `exp(log σ_eps)` and does not give exactly 0; with as many factors as traits it can stop with an `AssertionError` (87 of 300 simulated fits in the review). The repair exists only as a source patch, conflicts with the rebuilt PR 2133, and is not on this branch. Its docstring sentence belongs with that repair.
- The imputed standard error added for decision item 6 takes `log(σ_eps)`, so it needs a case for 0 when the two branches meet.

## After the independent review

- The extra starts of a Beta missing-predictor site inverted the prior precision without a guard, so a line-search step with an underflowing or overflowing predictor variance stopped the fit with a linear-algebra error. `_mi_beta_restarts` now returns the first result when the precision is not finite or not positive definite, or when the log-posterior is not finite.
- The singularity check at `σ_eps = 0` compares each squared pivot with its own variance, so the units of a trait no longer matter.
- `test_nbedge_1215.jl` uses sizes at which the base code gave `r` a standard error of thousands on the three design-matrix routes.
- The `fit_zinb_gllvm` and `fit_zinb_gllvm_cov` docstrings say that `confint` uses the observed curvature after a `:fisher` fit too.
- The news and docstring for item 24 no longer say that the fitter returns 0.

Checks after these changes, Totoro, both Julia versions, `--check-bounds=yes`: 21 test files (the new tests, every missing-predictor file, `test_postfit_tables.jl`, `test_diagnostics.jl`, the news check) pass, except the two lines of `test_parity_predict_missing_imputed.jl` named above on 1.10.12. The new assertions fail on the source they guard against. Beta fits with three equal observed `x` values (likelihood without a maximum): 17 and 19 of 40 stopped with an error before the guard on 1.10.12 and 1.13.1, none after it or on the base. Their logLik often differs from the base, in both directions. With a predictor SD of 1000, 60 of 60 fits return (1.10.12). `docs/make.jl` without deploying: exit 0 on 1.10.12.
