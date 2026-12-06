- **`miss_control` / `impute_model`: experimental front end for one modelled missing predictor (refs #1649).**
  A Gaussian `impute_model(@formula(x ~ z))` with `miss_control(predictor = "model")` is checked and then fitted by the existing `fit_gaussian_mi_fiml`. Discrete, grouped, and phylogenetic predictor models are not in this slice.
