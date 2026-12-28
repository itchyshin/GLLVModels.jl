- **`fit_gaussian_column_coef`: repeating a call now gives the same fit (refs #1649).** The
  starting values for the coefficient covariance were written into a copy, so each search
  started from whatever was in the computer's memory. Now and then an ordinary table stopped
  with `AssertionError: isfinite(phi_c) && isfinite(dphi_c)` or with "did not find a finite
  optimum", or gave a different answer, and the same call then worked when it was repeated.
  It could also return `converged = true` with a wrong answer (a coefficient variance of zero
  and a lower log-likelihood). Please run again any fit made with this function between
  6 December 2026 and this change.
  The starting values are now the intended ones. Estimates that had converged to the best
  fit stay the same to about 7 digits or better.
- **`fit_gaussian_column_coef`: a table with almost no residual variation no longer stops with
  an `AssertionError`.** A search that fails from one starting value is dropped and the others
  are used. If all of them fail, they are tried once more with a backtracking line search; a fit
  found that way has `converged = false`. If that also finds nothing, the error says what to
  check in the data. For such tables,
  look at `converged` before you use the fit. Even with `converged = true`, a coefficient
  variance of zero can be a poorer answer on small or badly scaled tables; scale predictors to
  a standard deviation near 1 and compare.
