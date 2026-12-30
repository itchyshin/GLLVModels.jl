- **NB residuals at the Poisson limit (refs #1149).** Dunn-Smyth residuals of row-effect NB2,
  grouped NB1 and hurdle NB2 fits, and the NB2 cell score and residual of `cv_gllvm`, no longer
  go wrong when the fitted data show no overdispersion (size near infinity, or NB1 φ near 0).
  They were formed from the rounded success probability r / (r + μ).
  The held-out log-likelihood that `cv_gllvm` reports for such NB2 fits therefore changes
  (refs #1871).
