PROVENANCE

Generated data and numeric outputs only. No gllvmTMB source is copied.

- R: R version 4.6.1 (2026-06-24)
- gllvmTMB: 0.9.0 git c6a2bced70daa1b8cdf2e1fa7679a5ec3fe4d4d9 (the parity scorecard pin); TMB 1.9.25
- TMB: openmp(1) before the fits; OPENBLAS_NUM_THREADS=1; OMP_NUM_THREADS=1
- Command: Rscript test/fixtures/parity_imputed_se/generate_imputed_se.R (22 Dec 2026, Linux)
- Formula: value ~ 0 + trait + mi(x) + latent(0 + trait | site, d = K, unique = FALSE), family = gaussian(), unit = "site"
- missing = miss_control(response = "include", predictor = "model"); impute = list(x = impute_model(x ~ covariates))
- control = gllvmTMBcontrol(n_init = 1L). Every fit reported convergence 0, with largest gradient entry below 8e-4.

Cases:

| case | data | seed | sites | traits | K | predictor model | missing x | missing response cells |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fix | ../parity_miss_miss_control/y_sites.csv, xz.csv | 1205 | 40 | 3 | 1 | x ~ z | 8 | 0 |
| s1 | s1_data.csv | 22701 | 60 | 3 | 1 | x ~ z | 10 | 12 |
| s2 | s2_data.csv | 22702 | 50 | 4 | 1 | x ~ 1 | 9 | 0 |
| s3 | s3_data.csv | 22703 | 120 | 6 | 2 | x ~ z + w | 16 | 6 |

In s1, site 16 has neither x nor any response, and one site with x has no response.

Each `<case>_r.csv` holds:

- `logLik`, `b_x` (the mi(x) slope), `sigma_x` (`report$sigma_mi`), `sigma_eps`;
- `estimate.<site>` and `std_error.<site>`: `imputed(fit)$estimate` and `$std_error` at each site with a missing x;
- `conditional_sd.<site>`: the same `sdreport` with `ignore.parm.uncertainty = TRUE`, the conditional standard deviation at the fitted parameters.

The data files are written with 17 significant digits and each fit reads the file back, so R and Julia use the same numbers.
