- **`fit_gaussian_column_coef`: repeating a call now gives the same fit (refs #1649).** The
  starting values for the coefficient covariance were written into a copy, so each search
  started from whatever was in the computer's memory. Now and then an ordinary table stopped
  with `AssertionError: isfinite(phi_c) && isfinite(dphi_c)` or with "did not find a finite
  optimum", or gave a different answer, and the same call then worked when it was repeated.
  The starting values are now the intended ones. Estimates that had converged to the best
  fit stay the same to about 7 digits or better.
- **`fit_gaussian_column_coef`: a table with almost no residual variation no longer stops with
  an `AssertionError`.** A search that fails from one starting value is dropped and the others
  are used. If all of them fail, the error says what to check in the data. For such tables,
  look at `converged` before you use the fit.
