- **Grouped-dispersion Wald intervals (NB1, Beta, Gamma, beta-binomial, Tweedie) use an exact gradient (refs #935).**
  `confint(fit, Y; method = :wald)` now differences the exact gradient of the objective
  instead of the objective itself, on the default link. It is faster, and standard errors
  can differ slightly from earlier releases. The estimates and log-likelihoods of the fits
  do not change.
