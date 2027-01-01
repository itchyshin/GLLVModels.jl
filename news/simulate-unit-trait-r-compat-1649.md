- **`simulate_unit_trait`: new keyword `r_compat` (refs #1649).** With `r_compat = true` the function
  follows gllvmTMB's `simulate_unit_trait`: intercepts are random when omitted, loadings and `psi` terms
  that are omitted are left out, the number of latent variables comes from the loading matrices, a single
  `psi` value is recycled over traits, and the result is a long table plus the true values, with `psi_W`
  kept apart from `sigma2_eps`. The default is `false`, and the default output for a fixed seed is unchanged.
