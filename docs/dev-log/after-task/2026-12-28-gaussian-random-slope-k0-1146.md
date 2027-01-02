# After task: K = 0 in the Gaussian and random-slope fitters

Date: 2026-12-28. Refs #1146.

## What changed

- `fit_gaussian_gllvm`, `fit_gllvm(Y; family = Normal())`, `fit_gaussian_random_slope` and `fit_poisson_random_slope` accept `K = 0`: the model without a latent factor. `Λ` is `p × 0`.
- `K = 0` also works with a mask, `missing` responses, an offset, `K_W`, `has_diag` and a phylogenetic block. `Lognormal()` and the R bridge's Gaussian route with `d = 0` use the same fitter, so they accept it too.
- PPCA has no rank-0 form. At `K = 0` the start value of the residual SD is the root mean square.
- With a zero mean and no other block, the residual SD is the only parameter and has a closed form. No optimizer runs, so `optim_result` is `nothing` and `optimizer_info(fit)` has no stages.
- Profile intervals on a fit with one parameter evaluate the likelihood directly. Optim refuses an empty parameter vector.
- `X_lv` and `aghq` need a latent factor and are refused at `K = 0` with an `ArgumentError`.
- The range message now reads `K must lie in 0:p`.

One behaviour is stricter. Called directly, the three fitters refuse `K = true` and `K = false`. Before, `true` was read as 1. `fit_gllvm` already refused a Bool (#1294), and `false` would now have been read as 0.

## Evidence

Kohaku, Linux x86_64, Julia 1.12.7, one thread per process.

- New file `test/auto/test_1146_k0_parity.jl`: 102 pass. On the code before the change it gave 2 pass, 7 fail and 8 errors, each caused by a `K` refusal. It also passes with `--check-bounds=yes`.
- The Gaussian cell in the issue (8 traits, 50 sites, one covariate): logLik -287.4118822, equal to the gllvmTMB 0.7.1 value to 1e-6 and to least squares to 1e-8.
- Log-likelihoods and estimates are checked against least squares for complete, masked and offset data, against a dense multivariate-Normal density for the phylogenetic and Gaussian random-slope fits, and against a separately coded Laplace value for a Poisson random intercept.
- Wald and profile limits are checked against their closed forms.
- 343 test files that use the Gaussian fitters or related code: 44,220 pass and 10 marked broken. One file, `test_parity_miss_ridge_path_twin.jl`, had 3 failures and 1 error. `ridge_path` had relied on the fitter to refuse `K = 0`. It now refuses `K = 0` itself, since there is no loading to penalise, and the test is unchanged.
- After that repair: 20 files (every file that names `ridge_path` or `loading_ridge`, the new file, the four edited files and the Bool file), 1,003 pass, 0 fail.
- About 45 calls on `K = 0` and `K = 1` fits side by side: none raised an unplanned error at `K = 0` only.

Four older tests changed. Two pinned the message `1:p`. Two used `K = 0` as the refused value for `fit_gaussian_random_slope`, and now use `K = -1`.

## Limits

- `extract_communality(fit)` and `extract_correlations(fit)` give `NaN` at `K = 0`: the unit tier has no loadings. `communality(fit; denominator = :site)` gives 0.
- `fit_gaussian_reml`, `fit_gaussian_pervar_gllvm`, `fit_zi_gllvm`, the missing-predictor fitters and `fit_latent_unique_unit_gaussian` still need `K ≥ 1`. The issue does not name them.
- The gllvmTMB comparison is one cell, the one in the issue. The random-slope fits were not compared with gllvmTMB, and R was not run.
- The full suite, the Documenter build, and Julia versions other than 1.12.7 were not run.
