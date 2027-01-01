- **`em_fit_phylo` and `em_fit_phylo_squarem`: restart when `σ_phy` stalls at zero (refs #1179).**
  The EM fitters could return a collapsed fit with `σ_phy = 0` and `converged = true`.
  They now restart once from a `Σ_phy`-scaled value and keep the restarted fit
  when it improves the log-likelihood with a non-collapsed `σ_phy`. Set
  `phy_unique_boundary_restart = false` to skip this restart. A fit that remains
  stalled has `EMPhyloFit.sigma_phy_boundary = true` and `converged = false`.
  Default starting values and the gradient fitters are unchanged.
