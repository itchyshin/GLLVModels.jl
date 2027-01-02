- **Clearer refusals for fixed coefficients, and covariates on extreme scales are now scaled
  (Gaussian `β_init`, `β_fixed`, covariate families).** A non-finite start value for a free
  coefficient used to end in `converged = false` with a `NaN` log-likelihood; it is now an
  `ArgumentError`. Non-finite or very large `β_fixed` indices give an `ArgumentError` instead of
  an `InexactError`. A covariate whose spread is so large or small that its variance overflowed
  or underflowed (about `1e±154`) was left unscaled; it is now scaled, so such fits can report
  different numbers. Ordinary covariates give the same arithmetic as before. Internal
  Destination-B and optimiser-record helpers gained consistency checks.
