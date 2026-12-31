- **`fit_gaussian_gllvm` with `K_phy > 0`: restart when the default start ends at `Λ_phy = 0` (refs #1163).**
  This covers `fit_phylo_dep_gllvm`, `fit_animal_dep_gllvm` and `fit_animal_latent_gllvm`.
  A default-start fit whose phylogenetic loadings collapse to zero is now restarted from four
  sets of lower-triangular loadings, two of them built from the trait means, and the higher point is kept, so such fits can report a
  different, higher log-likelihood than before. Fits with an explicit `λ_phy_init`, with
  `has_phy_unique = true` or with `X_lv` are unchanged.
  The restarts do not search every point: a restarted fit can still be a local optimum
  and report `converged = true`, so compare a few `λ_phy_init` values when the
  phylogenetic loadings matter.
