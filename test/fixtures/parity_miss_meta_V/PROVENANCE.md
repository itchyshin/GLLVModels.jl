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
