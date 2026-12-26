- **`fit_multinomial_gllvm_latent`: an unordered categorical response with one latent factor per site (experimental; refs #1649, #1682).**
  It has no covariates and one factor only. At least one site needs two or more observations;
  otherwise the call throws an `ArgumentError`, because the loadings cannot be estimated.
