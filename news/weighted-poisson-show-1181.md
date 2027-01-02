- **A Poisson fit with observation `weights` can be printed (refs #1181).** `show` and `summary` asked for the
  AIC, which is undefined with weights, so displaying the fit stopped with an `ArgumentError`. They now
  print the weighted objective and say that `logLik` and `AIC` are undefined.
