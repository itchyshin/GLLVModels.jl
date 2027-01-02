- **`fit_latent_unique_unit_gaussian`: `num_lv` is accepted as another name for `K`.** Giving both with
  different values is an `ArgumentError`, as are a non-finite `Y` or `X` and an unusable `g_tol`,
  `iterations` or `confint` level. The fit also has `GLLVModels.isconverged`.
