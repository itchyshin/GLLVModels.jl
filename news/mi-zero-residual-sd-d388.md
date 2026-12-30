- **`predict_missing(fit, x; y)` and `imputed(fit, x; y)`: a residual SD of exactly 0 is accepted.**
  Both calls used to stop with "σ_eps > 0" for a fit whose `σ_eps` is 0. They now return the
  conditional mean and standard error when the covariance of the observed responses of each site
  is still positive definite, as it can be with as many factors as traits. A site covariance that
  is not positive definite is still an error. `fit_gaussian_mi_fiml` itself is unchanged.
  The parameter part of the `imputed` standard error (refs #2070) holds the SD at 0 and takes
  `Λ Λᵀ` as the whole residual covariance; if that is singular, missing entries get `NaN` and
  `status = :information_not_pd`.
