- **`em_fit_phylo` and `em_fit_phylo_squarem`: cold restart after a `σ_phy` origin stall (refs #2291, #1179).**
  After the boundary restart of #1179, EM could still stop in a local optimum
  with `converged = true`, for example about 54 log-likelihood units below the
  gradient fit in the 25-tip, seed-3 cases. When the fit stalls at `σ_phy = 0`
  and `phy_unique_boundary_restart = true`, EM now also reruns from the default
  `(Λ_B, σ_eps)` with `σ_phy` set from the PPCA trait loadings, and keeps that
  fit only when its log-likelihood is finite and strictly higher than both the
  stalled fit and the scaled restart. The cold restart alone may run for up to
  `2 * max_iter` iterations (2,000 by default), stopping earlier when it
  converges; the `max_iter` limit of the initial fit and of ordinary fits is
  unchanged. The gradient fitters are unchanged.
