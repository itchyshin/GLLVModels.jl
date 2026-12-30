# PROVENANCE

Generated data and numeric outputs only. No gllvmTMB source is copied here.

- Generator: `generate_fixed_effect_priors.R` in this directory
- Command: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GLLVM_PARITY_R_LIBS=$R_LIBS_USER Rscript test/fixtures/fixed_effect_priors/generate_fixed_effect_priors.R`
- Seed: `set.seed(1206)` before the Gaussian draw
- R: 4.3.3 (2024-02-29)
- gllvmTMB: 0.9.1, git `79f276a56ed3c2c48fadc38c96e6e0feb514a668` (`main`)
- TMB: 1.9.25, with `TMB::openmp(1)` before the fit
- Matrix: 1.6.5
- Model: `value ~ 0 + trait`, `family = gaussian()`, `REML = FALSE`, `trait = "trait"`, `unit = "site"`, `p = 3`, `n = 30`, intercepts `c(-0.2, 0.5, 0.9)`, residual SD `0.6`
- Prior: coefficient `traitb`, mean `1`, sd `0.35`
- Control: `se = FALSE`, `n_init = 1`, `svd_start = FALSE`, `laplace_auto_refit = FALSE`
- `sigma.txt` is `exp(log_sigma_eps)` from `fit$opt$par` (one parameter of that name). `sigma()` is not used.
- `loglik.txt` is `as.numeric(stats::logLik(fit))`, the unpenalised Gaussian log-likelihood at the MAP point
- `convergence.txt` is `fit$opt$convergence` (`0`)
- Julia comparator: `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`, Julia 1.10.14

## Extension fixtures (binomial K=0, shared slope, Gaussian SEs)

- Generator: `generate_fixed_effect_priors_ext.R` in this directory
- Command: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 R_LIBS_USER=$HOME/R/library Rscript test/fixtures/fixed_effect_priors/generate_fixed_effect_priors_ext.R`
- This script does not rewrite `Y.csv`, `coef.csv`, `loglik.txt`, `sigma.txt`, or the constructor tables
- R: 4.3.3 (2024-02-29)
- gllvmTMB: 0.9.1, git `79f276a56ed3c2c48fadc38c96e6e0feb514a668` (`main`)
- TMB: 1.9.10 (Ubuntu `r-cran-tmb`), with `TMB::openmp(1)` before each fit
- Matrix: 1.6.5
- Control on every fit below: `se = TRUE`, `n_init = 1`, `svd_start = FALSE`, `laplace_auto_refit = FALSE`, `REML = FALSE`
- `*_coef.csv` column `se` is `sqrt(diag(vcov(fit)))`, the local approximate posterior SD (`attr(vcov(fit), "inference_status") == "local_approximate_posterior_curvature"`). `summary` / calibrated intervals stay withheld
- `*_loglik.txt` is `as.numeric(stats::logLik(fit))`, the unpenalised likelihood at the MAP
- Binomial logit: seed `12061`, `n = 40`, intercepts `c(-0.4, 0.2, 0.7)`, `family = binomial()`, prior `traitb` mean `1` sd `0.45`, formula `value ~ 0 + trait`
- Binomial probit: seed `12064`, `n = 30`, intercepts `c(-0.2, 0.3, 0.5)`, `family = binomial(link = "probit")`, prior `traitb` mean `0.4` sd `0.6`, formula `value ~ 0 + trait`
- Shared slope: seed `12062`, `n = 36`, `x = as.numeric(scale(rnorm(n))) * 0.5`, intercepts `c(-0.3, 0.4, 0.1)`, slope `0.8`, `family = binomial()`, priors `traitb` mean `1` sd `0.5` and `x` mean `0` sd `0.35`, formula `value ~ 0 + trait + x`
- `gauss_se.csv` refits the frozen `Y.csv` with the original prior (`traitb` mean `1` sd `0.35`, `family = gaussian()`). The refit coefficients stayed within `6e-12` of the frozen `coef.csv` under TMB 1.9.10

## K = 1, species-slope, loading-ridge and refusal fixtures

- Generator: `generate_fixed_effect_priors_k1.R` in this directory
- Command: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 R_LIBS_USER=$HOME/R/library Rscript test/fixtures/fixed_effect_priors/generate_fixed_effect_priors_k1.R`
- Writes only `bink1_*`, `binridge_*`, `binsp_*`, `gk1_*`, `gsp_*`, `aghq_*` and `refusal.csv`
- R: 4.3.3 (2024-02-29)
- gllvmTMB: 0.9.1, git `79f276a56ed3c2c48fadc38c96e6e0feb514a668` (`main`), installed with `R CMD INSTALL` from that checkout
- TMB: 1.9.10 (Ubuntu `r-cran-tmb`), with `TMB::openmp(1)` before the fits
- Matrix: 1.6.5
- Control on every pinned fit: `se = TRUE`, `n_init = 1`, `svd_start = FALSE`, `laplace_auto_refit = FALSE`, `REML = FALSE`, Laplace integration. Every fit has `fit$opt$convergence == 0`
- Latent term: `latent(0 + trait | site, d = 1, unique = FALSE)`, the loadings-only rank-one GLLVM (no per-trait Psi)
- `*_coef.csv` column `se` is `sqrt(diag(vcov(fit)))`, the local approximate posterior SD (`inference_status == "local_approximate_posterior_curvature"`)
- `*_loglik.txt` is `as.numeric(stats::logLik(fit))`, the unpenalised likelihood at the MAP
- `*_abs_loading.txt` is `abs(fit$report$Lambda_B)`; `*_sigma.txt` is `exp(log_sigma_eps)` from `fit$opt$par`
- `bink1`: seed `12071`, `n = 60`, intercepts `c(-0.3, 0.4, 0.8)`, loadings `c(0.9, -0.6, 0.5)`, `family = binomial()`, prior `traitb` mean `1` sd `0.45`, formula `value ~ 0 + trait + latent(...)`
- `binridge`: the `bink1` data and prior plus `loading_ridge = 0.8`
- `aghq`: the `bink1` data and prior with `gllvmTMBcontrol(fixed_effect_priors = pri, n_init = 1, svd_start = FALSE, aghq = 9)`. That control keeps the package default `aghq_ridge = 2`. The Laplace K=1 test does not read `aghq_coef.csv` or `aghq_loglik.txt`. The AGHQ pin is the later `aghq9_*` section, which sets `aghq_ridge = Inf`
- `binsp`: seed `12072`, `n = 48`, `x = as.numeric(scale(rnorm(n))) * 0.5`, intercepts `c(-0.2, 0.5, 0.1)`, slopes `c(0.6, -0.4, 1.0)`, formula `value ~ 0 + trait + trait:x`, priors `traitb` mean `1` sd `0.5` and `traita:x` mean `0` sd `0.35`
- `gk1`: seed `12073`, `n = 40`, intercepts `c(-0.2, 0.5, 0.9)`, loadings `c(0.8, 0.4, -0.5)`, residual SD `0.6`, `family = gaussian()`, prior `traitb` mean `1` sd `0.35`
- `gsp`: seed `12074`, `n = 36`, `x` as for `binsp`, intercepts `c(0.1, -0.4, 0.6)`, slopes `c(0.5, 1.2, -0.3)`, loadings `c(0.6, -0.5, 0.4)`, residual SD `0.5`, formula `value ~ 0 + trait + trait:x + latent(...)`, priors `traitb` mean `0` sd `0.3` and `traitb:x` mean `1` sd `0.25`
- `refusal.csv`: condition class from a Gaussian `REML = TRUE` fit and a Binomial `integration = "va"` fit, each with a `fixed_effect_priors` table

## AGHQ fixed-effect prior pin (2026-12-08)

- Generator: `generate_fixed_effect_priors_aghq.R` in this directory
- Command: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 R_LIBS_USER=$HOME/R/library Rscript test/fixtures/fixed_effect_priors/generate_fixed_effect_priors_aghq.R`
- Data: frozen `bink1_Y.csv` (seed `12071` in the K=1 generator). This script does not rewrite `bink1_*`, `aghq_coef.csv`, or `aghq_loglik.txt`
- R: 4.3.3 (2024-02-29)
- gllvmTMB: 0.9.1, git `79f276a56ed3c2c48fadc38c96e6e0feb514a668` (`main`), `R CMD INSTALL` from that checkout into `R_LIBS_USER`. `system.file("GIT")` is empty in the installed package
- TMB: 1.9.10 (Ubuntu `r-cran-tmb`), with `TMB::openmp(1)` before the fit
- Matrix: 1.6.5
- RcppEigen used to compile: system 0.3.4.0.0 (CRAN 0.5 conflicts with TMB's `array` on this toolchain). BH 1.90.0-1 was on the user library
- Model: the frozen binomial K=1 data, formula `value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE)`, `family = binomial()`, `REML = FALSE`, prior `traitb` mean `1` sd `0.45`
- Control: `se = TRUE`, `n_init = 1`, `svd_start = FALSE`, `aghq = 9`, `aghq_ridge = Inf`. The default `aghq_ridge = 2` is a separate loading penalty (`0.5 * ||lambda||^2 / tau^2`). Julia refuses a finite loading ridge together with AGHQ, so this pin turns that ridge off. `aghq9_meta.txt` records `ridge_penalty=0`, and `optimization_nll = likelihood_nll + fixed_effect_prior_nll`
- `aghq9_coef.csv` column `se` is `sqrt(diag(vcov(fit)))` matched to `names(coef(fit))`. `inference_status` is `local_approximate_posterior_curvature`. Loadings in that covariance are `NA`; the test does not pin loading SEs
- `aghq9_loglik.txt` is `as.numeric(stats::logLik(fit))`, the unpenalised AGHQ marginal at the MAP (`-likelihood_nll`)
- `aghq9_optimization_nll.txt` is `objective_components$optimization_nll`
- `aghq9_abs_loading.txt` is `abs(fit$report$Lambda_B)`
- Julia comparator: `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`, Julia 1.10.14. The `traita` intercept is not asserted (see the test comment)

## Penalised-objective decomposition pin (2026-12-08)

- Generator: `generate_fixed_effect_priors_components.R` in this directory
- Command: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 R_LIBS_USER=$HOME/R/library Rscript test/fixtures/fixed_effect_priors/generate_fixed_effect_priors_components.R`
- Re-fits the frozen `bin_logit_Y.csv`, `bin_probit_Y.csv`, `slope_Y.csv` (+ `slope_x.txt`), `Y.csv` and `gk1_Y.csv` with the same priors and controls as `generate_fixed_effect_priors_ext.R` / `generate_fixed_effect_priors_k1.R`. Does not rewrite any frozen file; writes only `components.csv`, `components_prior_sds.csv` and `confint_refusal.csv`
- R: 4.3.3 (2024-02-29)
- gllvmTMB: 0.9.1, git `79f276a56ed3c2c48fadc38c96e6e0feb514a668` (`main`), `R CMD INSTALL` from that checkout into `R_LIBS_USER`
- TMB: 1.9.10 (Ubuntu `r-cran-tmb`), with `TMB::openmp(1)` before each fit
- Matrix: 1.6.5
- RcppEigen used to compile: system 0.3.4.0.0 (CRAN 0.5 conflicts with TMB's `array` on this toolchain). BH 1.84.0 was on the user library
- Control on every fit: `se = TRUE`, `n_init = 1`, `svd_start = FALSE`, `laplace_auto_refit = FALSE`, `REML = FALSE`, Laplace integration. Each fit has `fit$opt$convergence == 0`. The generator asserts (`stopifnot`) that each re-fit reproduces the frozen `*_coef.csv` within the scorecard comparator, that `ridge_penalty == 0` and `kernel_psi_sd_prior_nll == 0`, and that `optimization_nll == likelihood_nll + fixed_effect_prior_nll`
- `components.csv` columns are `objective_components` fields: `likelihood_nll`, `ridge_penalty`, `fixed_effect_prior_nll`, `kernel_psi_sd_prior_nll`, `optimization_nll`. `optimization_nll` is the penalised objective nlminb minimised; `fixed_effect_prior_nll` is the Normal negative log density (constant included) at the fitted coefficients the prior names
- `components_prior_sds.csv` records each fit's prior rows (`coefficient`, `mean`, `sd`) as carried into the fit. The standardized-constructor calibrated SDs are pinned separately by `constructor_sds.csv`
- `confint_refusal.csv` records the condition class `stats::confint(fit)` raises on a prior-penalised probit-binomial and Gaussian fit: `gllvmTMB_fixed_prior_inference_unsupported`. gllvmTMB withholds calibrated intervals for these fits (`vcov` is `local_approximate_posterior_curvature`); Julia `confint` refuses the same fits
- Julia comparator: `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`, Julia 1.10.14

## Wave 2: latent rank K = 2 and multiple-SD intercept blocks

- Generator: `generate_fixed_effect_priors_wave2.R` in this directory
- Command: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 R_LIBS_USER=$HOME/R/library Rscript test/fixtures/fixed_effect_priors/generate_fixed_effect_priors_wave2.R`
- Writes only `bink2_*`, `binmulti_*`, `gk2_*`, `gmulti_*`, `wave2_components.csv` and `wave2_prior_sds.csv`. Earlier fixtures are not rewritten
- R: 4.3.3 (2024-02-29)
- gllvmTMB: 0.9.1, git `79f276a56ed3c2c48fadc38c96e6e0feb514a668` (`main`), installed with `R CMD INSTALL` from that checkout into `R_LIBS_USER`
- TMB: 1.9.10 (Ubuntu `r-cran-tmb`), with `TMB::openmp(1)` before each fit
- Matrix: 1.6.5
- RcppEigen used to compile: system 0.3.4.0.0 (CRAN 0.5 conflicts with TMB's `array` on this toolchain). BH 1.84.0, fmesher 0.5.0 (CRAN), glmmTMB 1.1.8 on the user library
- Control on every fit: `se = TRUE`, `n_init = 1`, `svd_start = FALSE`, `laplace_auto_refit = FALSE`, `REML = FALSE`, Laplace integration. Each fit has `fit$opt$convergence == 0`. The generator asserts (`stopifnot`) `ridge_penalty == 0`, `kernel_psi_sd_prior_nll == 0`, `optimization_nll == likelihood_nll + fixed_effect_prior_nll`, and that `fixed_effect_prior_nll` equals the summed Normal negative log densities at the fitted coefficients
- `bink2`: seed `12081`, **p = 5** traits (levels `a,b,c,d,e`), `n = 120`, intercepts `c(-0.3, 0.5, 0.7, -0.2, 0.4)`, loadings `lambda1 = c(0.9,-0.6,0.5,0.3,-0.4)`, `lambda2 = c(0.2,0.7,-0.4,0.6,0.1)`, `family = binomial()`, latent `latent(0 + trait | site, d = 2, unique = FALSE)`, prior `traitb` mean `1` sd `0.45`. Five traits (not three) keep the rank-2 loading well-identified; with p = 3 a rank-2 loading drives one coordinate to a divergent boundary ridge no two optimizers land on identically
- `binmulti`: seed `12082`, `p = 3`, `n = 70`, intercepts `c(-0.2, 0.6, 0.1)`, `family = binomial()`, K = 0 (`value ~ 0 + trait`), one Normal per trait intercept: `traita` mean `0` sd `0.5`, `traitb` mean `1` sd `0.3`, `traitc` mean `-0.5` sd `0.8`
- `gk2`: seed `12083`, `p = 3`, `n = 60`, intercepts `c(-0.2, 0.5, 0.9)`, loadings `lambda1 = c(0.8,0.4,-0.5)`, `lambda2 = c(-0.3,0.6,0.2)`, residual SD `0.5`, `family = gaussian()`, latent `d = 2`, prior `traitb` mean `1` sd `0.35`
- `gmulti`: seed `12084`, `p = 3`, `n = 50`, intercepts `c(0.1, -0.4, 0.6)`, residual SD `0.7`, `family = gaussian()`, K = 0, one Normal per trait intercept: `traita` mean `0` sd `0.4`, `traitb` mean `1` sd `0.3`, `traitc` mean `-0.5` sd `0.7`
- `*_coef.csv` column `se` is `sqrt(diag(vcov(fit)))`, the local approximate posterior SD (`inference_status == "local_approximate_posterior_curvature"`); `*_loglik.txt` is `as.numeric(stats::logLik(fit))` (unpenalised at the MAP); `*_sigma.txt` is `exp(log_sigma_eps)` from `fit$opt$par`
- `*_gram.csv` (K = 2 cells only) is the identified loading Gram `G = Lambda_B %*% t(Lambda_B)` (rotation/column-sign invariant, so comparable across engines; the raw K > 1 loadings are not)
- `wave2_components.csv` / `wave2_prior_sds.csv` mirror the `components.csv` / `components_prior_sds.csv` format (penalised-objective decomposition and prior rows per case)
- `bink2` leaves the near-zero unpenalised `traita` intercept unasserted on the Julia side: Julia is fully converged there (stable from `g_tol = 1e-8` to `1e-12`) while R's default nlminb stop lands 1.26e-5 away against an 8.63e-6 relative bound — a flat-coordinate stopping difference, as with `traita` under AGHQ
- Julia comparator: `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`, Julia 1.10.14
