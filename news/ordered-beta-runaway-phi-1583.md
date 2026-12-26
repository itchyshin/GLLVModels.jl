- **`fit_ordered_beta_gllvm`: a run-away precision is no longer reported as converged (refs #1583).**
  Data whose observed interior values (0 < y < 1) are all identical are refused with an
  `ArgumentError`. For nearly identical values (0.5 plus noise of 1e-9) the optimiser still ran to
  `φ ~ 1e13` or more and returned `converged = true`. A fitted `φ` above `1e12` (or non-finite)
  now returns `converged = false` and `loglik = -Inf`. Fits with real variation are unchanged.
