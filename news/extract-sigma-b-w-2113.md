- **`extract_Sigma_B(fit)` and `extract_Sigma_W(fit)`: the gllvmTMB names for the two covariance tiers (refs #1649).** They return `(Sigma_B, R_B)` and `(Sigma_W, R_W)`, the same matrices as `extract_Sigma` at `level = :unit` and `level = :unit_obs`.
  On a Gaussian fit with `has_diag = true` and `K_W == 0`, `Sigma_B` already contains `Sigma_W`, so do not add them.
