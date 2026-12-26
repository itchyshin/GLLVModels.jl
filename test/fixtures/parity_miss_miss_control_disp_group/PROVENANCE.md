# PROVENANCE

Generated data and numeric outputs only. No gllvmTMB source is included.

- Command: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript test/fixtures/parity_miss_miss_control_disp_group/generate_miss_miss_control_disp_group.R`
- In R, `TMB::openmp(1)` before any fit. `gllvmTMBcontrol(se = FALSE)` during the fit, then `standard_errors()` for the Wald table.
- R 4.3.3 (2024-02-29)
- gllvmTMB 0.9.1, git `79f276a56ed3c2c48fadc38c96e6e0feb514a668` (`main` at generation)
- Seeds: NB2 1701, Gamma 1702, Beta 1703. One draw each. Not redrawn.
- n = 60 sites, p = 3 traits, K = 1. `x` missing at sites 4, 11, 18, 27, 36, 45, 52, 58.
- `*_shared_baseline.csv` is `fit_gllvm_mi` with no `disp_group` keyword. Originally recorded at parent head `61946336fb5d59a9fbfca427239e0c715b749493` (Julia 1.10.14). Refreshed after merging current `main`, whose missing-predictor Laplace log-det uses observed curvature, so the default shared fit is the current default rather than the December parent. Julia 1.10.14. `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`.

## nb2b (second NB2 draw, finite dispersions)

- Command: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript test/fixtures/parity_miss_miss_control_disp_group/generate_miss_miss_control_disp_group_nb2b.R`
- Same model and R control surface as the first NB2 fixture. Seed `1717`, one draw, not redrawn.
- Larger counts (intercepts `1.8, 2.0, 1.6`, slope `0.4`, LV loadings `0.35, -0.30, 0.30`) and moderate overdispersion (true `size = 2.5, 3.5, 2.0`) so that all three per-trait dispersions estimate finite and well away from the Poisson limit (R φ = 2.526, 3.856, 5.054). This cell pins all three phi; the first NB2 fixture (nb2) keeps phi.t1 unasserted on its Poisson-limit draw.
- R 4.3.3, gllvmTMB 0.9.1 git `79f276a56ed3c2c48fadc38c96e6e0feb514a668`.
- `nb2b_shared_baseline.csv` is the `fit_gllvm_mi` default (no `disp_group`) fit, refreshed with the other shared baselines after merging current `main`. Julia 1.10.14. `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`.
