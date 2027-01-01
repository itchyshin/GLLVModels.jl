- **`em_fit_phylo`: a `Σ_phy` that is not the covariance of the tree `phy` is refused
  (refs #1828).** When both were given, `Σ_phy` was ignored with no message. It must now agree
  with `sigma_phy_dense(phy)` to a relative 1e-3, so a rounded matrix is still accepted. Use
  `force_dense_estep = true`, or leave out `phy`, to fit with `Σ_phy`. A `λ_init` that is not
  `p × K_B` is an error too; it used to change the rank of the fit.
- **`em_fit_phylo` and `em_fit_phylo_squarem`: an all-zero or non-finite `σ_phy_init` is refused
  (refs #1936).** From an all-zero start the phylogenetic effect stays at zero, and the fit came
  back with `converged = true`. A start with some zeros gives a warning.
- **`fit_phylo_latent_gllvm`: a `vcv` (or `A`) or `Ainv` that is not symmetric or not finite is
  refused (refs #1937).** Only the upper triangle of `vcv` was read, so a matrix that was not
  symmetric was fitted as if it were. A difference up to 1e-5 of the largest entry counts as rounding.
- **`fit_relaxed_clock`: variance settings that are not positive are refused (refs #1858).** A zero
  or `NaN` variance ran all iterations and returned a fit full of `NaN`. `τ²_floor = 0` and
  `fix_τ² = Inf` are still allowed.
