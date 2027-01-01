- **`fit_mixed_gllvm` warns when an NB2 trait's size reaches the Poisson limit (refs #1023).** Before, such a fit
  could end with `r` of 1e13 and `converged = true` with nothing on screen. A trait with `r` above 1e6 is now named
  in a warning, as in the grouped NB2 routes. Estimates, log-likelihood and `converged` are unchanged.
