- **`predict`, `fitted` and `residuals` on Poisson and binomial fits refuse impossible responses
  (refs #1513).** A negative count, or more successes than trials, gave finite fitted values with
  no meaning. For a binomial fit made with trial counts this includes a call without `N`; the
  message says to pass it. Unobserved cells are not checked.
- **`predict` on a row-effect fit needs as many sites as the fit (refs #1572).** A `Y` with one
  site was spread over all sites of the fit. It is now a `DimensionMismatch`.
- **`extract_proportions`: an unknown `level` for the shared component is refused (refs #1813).**
  Any level other than `:total` was read as `:unit`, with no message. The levels are `:unit` (or
  `:B`) and `:total`.
- **`extract_coevolution_modules` checks its matrix and trait numbers (refs #1950).** A matrix that
  is not symmetric gave results with no message. It is now an `ArgumentError`, as are a matrix
  that is not finite, an empty trait list and a trait number outside the matrix.
- **A `NaN` or `Inf` in `X_lv` is refused by the Gaussian fit (refs #1654).** The fit came back with
  `logLik = -Inf`. The message now names the first bad cell.
