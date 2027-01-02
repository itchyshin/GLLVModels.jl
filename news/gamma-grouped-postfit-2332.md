- **Post-fit calls on a grouped-shape Gamma fit (`GammaGroupedFit`).** `simulate`,
  `ordination_uncertainty`, `latent_score_sd`, `extract_Sigma`, `rotate_loadings` and
  `extract_rotated_loadings_table` now work on it. This is the fit that
  `gllvm(@formula(y ~ 1), ...; family = Gamma())` returns since it fits one shape per trait;
  these calls raised a `MethodError` on it. Each trait uses its own shape (#2332).
