- **Gamma fits: a shape of `1e8` or more is now reported as not converged, as in gllvmTMB.**
  Applies to `fit_gamma_gllvm`, `fit_gamma_gllvm_grouped` and `fit_gamma_gllvm_grouped_cov`
  (before: above `1e12`). The estimates and log-likelihoods do not change. Near-deterministic
  data whose large shape is well identified are now not converged too. Beta is unchanged.
