PROVENANCE

Generated data and numeric outputs only. No gllvmTMB source is copied.

- R: R version 4.3.3 (2024-02-29)
- gllvmTMB: 0.9.1 git 79f276a56ed3c2c48fadc38c96e6e0feb514a668
- TMB: openmp(1) before the fits; OPENBLAS_NUM_THREADS=1; OMP_NUM_THREADS=1
- control: gllvmTMBcontrol(se = FALSE). Point estimates only.
- Command: Rscript test/fixtures/parity_miss_miss_control/generate_miss_miss_control_disp.R
- Seeds, one each, none discarded: NB2 1501, Gamma 1502, Beta 1503
- n = 40 sites, p = 3 traits (t1, t2, t3), K = 1, unique = FALSE
- No missing predictor. Missing response cells (site, trait), 1-based:
  (4,1) (9,2) (14,3) (20,1) (25,2) (28,3) (33,1) (36,2), and site 15 all three traits.
- Formula: value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE)
- unit = "site"
- Families: nbinom2(); Gamma(link = "log"); Beta(link = "logit").
  Dispersion is gllvmTMB's default per-trait vector (phi_nbinom2, phi_gamma, phi_beta).
- Two fits on the stored matrix: missing = miss_control(response = "include")
  and response = "drop". Drop logs "dropped 11 rows with NA response".
- The stored matrix is what both fits use (written at digits = 17, then read back).
- Truth used only to simulate. The pin compares fitted values, not the truth.
  NB2: beta (0.2, -0.3, 0.5), lambda (0.7, -0.4, 0.55), size (2, 1.5, 3).
  Gamma: beta (0.1, 0.4, -0.2), lambda (0.6, -0.45, 0.5), shape (2.5, 1.8, 3.2).
  Beta: beta (-0.2, 0.3, 0.1), lambda (0.5, -0.35, 0.4), precision (8, 6, 12).
