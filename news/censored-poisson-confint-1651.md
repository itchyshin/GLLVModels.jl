- **`confint` and `vcov` accept `CensoredPoissonFit` (refs #1651).** Wald and
  profile intervals are available for right-censored Poisson fits, and the Wald
  standard errors match `gllvmTMB` 0.9.0 on a stored data set. `method = :bootstrap`
  throws an `ArgumentError`, because the censoring limits of the uncensored cells are
  not known. `CensoredPoissonFit` gains the fields `Yc` and `Nc` (the censoring design
  of the fit), so its positional constructor takes nine arguments instead of seven.
