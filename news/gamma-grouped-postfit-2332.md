- **`simulate`, `ordination_uncertainty` and `latent_score_sd` now work on a grouped-shape
  Gamma fit (`GammaGroupedFit`).** This is the fit that
  `gllvm(@formula(y ~ 1), ...; family = Gamma())` returns since it fits one shape per trait;
  the three calls raised a `MethodError` on it. Each trait uses its own shape (#2332).
