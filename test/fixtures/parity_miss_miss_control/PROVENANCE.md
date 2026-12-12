PROVENANCE

Generated data and numeric outputs only. No gllvmTMB source is copied.

- R: R version 4.3.3 (2024-02-29)
- gllvmTMB: 0.9.1 git 79f276a56ed3c2c48fadc38c96e6e0feb514a668
- TMB: openmp(1) before the fit; OPENBLAS_NUM_THREADS=1; OMP_NUM_THREADS=1
- Command: Rscript test/fixtures/parity_miss_miss_control/generate_miss_miss_control.R
- Seed: 1205
- n = 40 sites, p = 3 traits (t1, t2, t3), K = 1, unique = FALSE
- Missing x sites (1-based): 3, 7, 11, 18, 22, 29, 33, 37
- Formula: value ~ 0 + trait + mi(x) + latent(0 + trait | site, d = 1, unique = FALSE)
- unit = "site"
- missing = miss_control(predictor = "model")
- impute = list(x = impute_model(x ~ z)), family = gaussian()
- Truth used only to simulate: a = (-0.4, 0.3, 0.8), b_x = 0.7,
  mu_x = 0.2, gamma_z = -0.5, sigma_x = 0.8, sigma_eps = 0.45,
  lambda = (0.9, -0.4, 0.6). The pin compares fitted values, not the truth.

