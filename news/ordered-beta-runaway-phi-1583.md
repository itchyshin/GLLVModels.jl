- **`fit_ordered_beta_gllvm`: a run-away precision is no longer reported as converged (refs #1583).**
  When every observed cell is the same interior value (zero variance, no 0s or 1s), the
  likelihood grows without bound in the Beta precision and the optimiser ran to
  `φ ~ 1e19` while still returning `converged = true`. A fitted `φ` above `1e12` (or
  non-finite) now returns `converged = false` and `loglik = -Inf`. Fits with real
  variation are unchanged.
