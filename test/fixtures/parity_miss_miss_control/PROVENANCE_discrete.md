PROVENANCE

Generated data and numeric outputs only. No gllvmTMB source is copied.

- R: R version 4.3.3 (2024-02-29)
- gllvmTMB: 0.9.1 git 79f276a56ed3c2c48fadc38c96e6e0feb514a668
- TMB: openmp(1) before either fit; OPENBLAS_NUM_THREADS=1; OMP_NUM_THREADS=1
- control: gllvmTMBcontrol(se = FALSE). Point estimates only; standard errors were not requested.
- Command: Rscript test/fixtures/parity_miss_miss_control/generate_miss_miss_control_discrete.R
- Poisson seed 1206. n = 40 sites, p = 3 traits (t1, t2, t3), K = 1, unique = FALSE, family = poisson().
- Poisson missing x sites (1-based): 3, 7, 11, 18, 22, 29, 33, 37
- Poisson formula: value ~ 0 + trait + mi(x) + latent(0 + trait | site, d = 1, unique = FALSE)
- Poisson impute: list(x = impute_model(x ~ 1)); missing = miss_control(predictor = "model"); unit = "site"
- Poisson truth used only to simulate: beta = (-0.2, 0.4, 0.1), b_x = 0.55,
  mu_x = 0.15, sigma_x = 0.7, lambda = (0.8, -0.55, 0.6).
- Binomial seed 1207. n = 40, p = 3, K = 1, unique = FALSE, family = binomial(), 8 trials.
- Binomial missing x sites (1-based): 4, 9, 14, 19, 24, 31, 36
- Binomial formula: cbind(success, failure) ~ 0 + trait + mi(x) + latent(0 + trait | site, d = 1, unique = FALSE)
- Binomial impute: list(x = impute_model(x ~ 1)); missing = miss_control(predictor = "model"); unit = "site"
- Binomial truth used only to simulate: beta = (0.2, -0.3, 0.15), b_x = 0.6,
  mu_x = 0.1, sigma_x = 0.55, lambda = (0.4, -0.25, 0.2), trials = 8.
- The pin compares fitted values, not the simulation truth.
- sigma_eps is not a parameter of these families and is not written.

