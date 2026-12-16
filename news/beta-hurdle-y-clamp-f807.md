- **Beta-hurdle: responses below 1e-6 and above 1 − 1e-6 keep their own density.** The positive part of `BetaHurdle` (`fit_beta_hurdle_gllvm`, `beta_hurdle_marginal_loglik_laplace`, `residuals`) no longer clamps the response to [1e-6, 1 − 1e-6].
  A response beyond the clamp was scored at it, so the Λ = 0 marginal of one `y = 1e-8` cell was 2.30 above the exact independent log-likelihood and its Dunn-Smyth residual sat at the clamp.
  The guard is now the plain Beta family's (`[1e-12, 1 − 1e-12]`, for exact 0/1 data only). Values for responses inside [1e-6, 1 − 1e-6] are bit-identical.
