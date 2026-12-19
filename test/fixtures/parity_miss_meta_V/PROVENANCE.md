# PROVENANCE — miss_meta_V / block_V

Generated values only. No gllvmTMB source is copied into this fixture.

| Item | Value |
| --- | --- |
| Tool | `Rscript test/fixtures/parity_miss_meta_V/generate_block_V_fixture.R` |
| R | 4.3.3 (2024-02-29) |
| cli | 3.6.6 (user library; `block_V` calls `cli::cli_abort` only on errors) |
| gllvmTMB | itchyshin/gllvmTMB `main` `1763c294b874ef2eb55dac73383d157d5200b7f5` |
| Function | `block_V` in `R/two-stage.R`, sourced from that checkout (`GLLVM_TMB_ROOT`) because the package was not installed |
| Threads | `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` |
| Seed | none (every case is deterministic) |
| Output | `block_V_fixture.toml` |
| Comparator | `abs(a-b) <= 1e-6 + 1e-4*max(abs(a), abs(b))` |

`meta_V` / `meta_known_V` in R are formula markers and return `NULL`. They are not in the `block_V` numeric fixture.

## known_v_fit_fixture.toml

Generated values only. No gllvmTMB source is copied into this fixture.

| Item | Value |
| --- | --- |
| Tool | `Rscript test/fixtures/parity_miss_meta_V/generate_known_v_fit_fixture.R` |
| R | 4.3.3 (2024-02-29) |
| gllvmTMB | 0.9.1, itchyshin/gllvmTMB `main` `79f276a56ed3c2c48fadc38c96e6e0feb514a668`, installed from that checkout |
| TMB | 1.9.25 |
| Threads | `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `TMB::openmp(1)` |
| Seeds | 131 diagonal `meta_V` / `meta_known_V`; 132 `block_V`; 133 covariate |
| Calls | `gllvmTMB(value ~ 0 + trait + meta_V(V = V), ..., known_V = V, family = gaussian(), REML = FALSE, estimator = "ml")` and the `meta_known_V` alias on the same diagonal data; `block_V(..., rho_within = 0.35)`; `value ~ 0 + trait + x + meta_V(V = V)` |
| Control | `gllvmTMBcontrol(n_init = 1, init_jitter = 0, optimizer = "nlminb", integration = "laplace", aghq = FALSE, se = TRUE)` |
| Output | `known_v_fit_fixture.toml` |
| Comparator | `abs(a-b) <= 1e-6 + 1e-4*max(abs(a), abs(b))` |

`sigma2` is `exp(2 * log_sigma_eps)`. `se_sigma2` is the delta-method standard error `abs(2 * sigma2 * se(log_sigma_eps))` from the TMB fixed-effect `sdreport`. The Laplace path adds `1e-8` to the diagonal of `V` before the random-effect prior.

## poisson_known_v_fixture.toml

Generated values only. No gllvmTMB source is copied into this fixture.

| Item | Value |
| --- | --- |
| Tool | `Rscript test/fixtures/parity_miss_meta_V/generate_poisson_known_v_fixture.R` |
| R | 4.3.3 (2024-02-29) |
| gllvmTMB | 0.9.1, itchyshin/gllvmTMB `main` `79f276a56ed3c2c48fadc38c96e6e0feb514a668`, installed from that checkout |
| TMB | 1.9.25 |
| Threads | `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `TMB::openmp(1)` |
| Seeds | 141 diagonal `meta_V` / `meta_known_V`; 142 `block_V` (`rho_within = 0.25`); 143 covariate `~ 0 + trait + x` |
| Calls | `gllvmTMB(..., family = poisson(), known_V = V, REML = FALSE, estimator = "ml")` with `meta_V(V = V)` and the `meta_known_V` alias |
| Control | `gllvmTMBcontrol(n_init = 1, init_jitter = 0, optimizer = "nlminb", integration = "laplace", aghq = FALSE, se = TRUE)` |
| Output | `poisson_known_v_fixture.toml` |
| Comparator | `abs(a-b) <= 1e-6 + 1e-4*max(abs(a), abs(b))` |

`V` is the covariance of the Gaussian random effect on the log-mean. The Laplace path adds `1e-8` to `diag(V)`. `log_sigma_eps` is not estimated.

## exact_pair_fixture.toml

Generated values only. No gllvmTMB source is copied into this fixture.

| Item | Value |
| --- | --- |
| Tool | `Rscript test/fixtures/parity_miss_meta_V/generate_exact_pair_fixture.R` |
| R | 4.3.3 (2024-02-29) |
| gllvmTMB | 0.9.1, itchyshin/gllvmTMB `main` `79f276a56ed3c2c48fadc38c96e6e0feb514a668`, installed from that checkout |
| TMB | 1.9.25 |
| Threads | `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `TMB::openmp(1)` |
| Seed | 221. 24 species, traits `t1`/`t2`/`t3`, `K_phy = 0.65^|i-j|`, `K_tip = 0.20^|i-j|`, diagonal `V` |
| Calls | `value ~ 0 + trait + kernel_latent(..., name = "phy", unique = TRUE) + kernel_latent(..., name = "tip", unique = TRUE) + meta_V(V = V, type = "exact")`, and the same data with `meta_known_V`. `known_sigma_eps = 0`, `family = gaussian()`, `unit = cluster = "species"` |
| Control | `gllvmTMBcontrol(n_init = 1, init_jitter = 0, optimizer = "nlminb", integration = "laplace", aghq = FALSE, se = TRUE)` |
| Output | `exact_pair_fixture.toml` |
| Comparator | `abs(a-b) <= 1e-6 + 1e-4*max(abs(a), abs(b))` on the marginal log-likelihood evaluated at the reported `(beta, theta, psi)` |

`known_sigma_eps = 0` selects the dense paired-kernel Gaussian marginal. `V` is added on the observed cells with no `1e-8` ridge. `sigma_eps` is 0. Four of the six `psi` entries are on the boundary 0; `pdHess` is still true. A two-trait draw (seed 151, 8 species, `K_tip = I`) converged with `pdHess = FALSE` and was not written.
