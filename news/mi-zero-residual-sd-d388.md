- **`predict_missing(fit, x; y)` and `imputed(fit, x; y)`: a residual SD of exactly 0 is accepted.**
  A `fit_gaussian_mi_fiml` fit with as many factors as traits may report `σ_eps = 0`. The data
  then settle only the sum `Λ Λᵀ + σ_eps² I`, not how it splits between the loadings and the
  residual SD. This can come out on ordinary data too, mostly when the traits are in large units.
  Both calls used to stop with "σ_eps > 0"; they now return the conditional mean and standard
  error, which depend on the sum only. A site covariance that is not positive definite is still
  an error.
