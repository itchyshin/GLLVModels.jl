# PROVENANCE — column_coef fixture

Generated data and numeric outputs only. No gllvmTMB source is copied.

- Command: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript test/fixtures/column_coef/generate_column_coef_fixture.R`
- R: `TMB::openmp(1)` before the fits. `unit = "unit"`, `trait = "trait"`, `REML = FALSE`, `estimator = "ml"`, `family = gaussian()`, `gllvmTMBcontrol(se = TRUE)`.
- Design: `n = 20` sites, `p = 4` traits. `x = qnorm((1:n - 0.5) / n)`. Trait intercepts `c(0.3, -0.2, 0.5, -0.1)`, slopes `c(-0.7, 0.2, 0.9, -0.4)`, residual `matrix(sin(seq_len(p * n)) * 0.2, nrow = n)`. Shared mean `0.25`. No RNG.
- R: R version 4.3.3 (2024-02-29)
- gllvmTMB: 0.9.1 git 1763c294b874ef2eb55dac73383d157d5200b7f5
- TMB: 1.9.10
- Written: 2026-12-06 13:21:09 UTC
