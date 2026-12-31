- **`fit_gaussian_pervar_gllvm`: seeded restarts when a fit ends at a zero unique variance (refs #736).**
  The likelihood can have several optima. On the default EM route, a fit that ends unconverged or
  with a unique variance at zero is now also started from 5 random points with fixed seeds, and the
  result is replaced only when a numerically stable recomputation of the restart's log-likelihood
  agrees with it and is higher. Other fits are unchanged.
