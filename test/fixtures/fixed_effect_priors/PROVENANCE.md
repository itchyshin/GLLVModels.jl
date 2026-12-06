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
