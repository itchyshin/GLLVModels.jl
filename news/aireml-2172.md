- **`fit_gaussian_reml` gains `algorithm = :ai_reml`, an average-information search for the same REML optimum (refs #2172).**
  The default stays `:lbfgs`. When every trait has its own coefficients for one site-level design (trait
  intercepts only, for example) `:ai_reml` uses the closed-form optimum and runs no search. If the search
  cannot finish, L-BFGS takes over. `GaussianREMLFit` has two new fields, `algorithm` and `fallback_used`.
