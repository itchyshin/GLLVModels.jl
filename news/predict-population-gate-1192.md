- **`predict(fit, X)` with a design but no responses gives a clear error on fits that
  cannot predict new sites (refs #1192).** NB2, NB1 and beta-binomial grouped-dispersion,
  species-specific, zero-inflated, constrained-ordination and fourth-corner covariate
  fits, and Gaussian fits with a design, now throw an `ArgumentError` that names the fit types that
  can predict from a design alone and, where one exists, the call for predictions at the
  observed sites. Before, the call failed with a `MethodError`. The page "Working with a
  fit" lists the fits that support new-site prediction. No working call changes.
