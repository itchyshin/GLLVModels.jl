- **`fit_spatial_dep_gllvm`: Gaussian SPDE spatial_dep (refs #1649).**
  Arc 1 fits a separable Matérn field on a mesh: shared range, unstructured
  cross-trait covariance, and per-trait residual variances. A call with no
  mesh still raises `ArgumentError`. `spatial_dep` is unchanged. `κ` starts
  at `1 / extent` of the coordinates and the fit reports `converged = false` when
  `κ` is not estimated.
