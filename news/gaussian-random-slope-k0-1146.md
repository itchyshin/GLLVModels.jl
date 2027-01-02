- **`fit_gaussian_gllvm`, `fit_gllvm(Y; family = Normal())`, `fit_gaussian_random_slope` and
  `fit_poisson_random_slope` accept `K = 0`, the model without a latent factor (refs #1146).**
  Before, they raised an `ArgumentError`. `X_lv`, `aghq` and `ridge_path` still need `K ≥ 1`.
  Called directly, the three fitters now refuse `K = true` and `K = false` (`true` was read as 1).
  Results for `K ≥ 1` are unchanged.
