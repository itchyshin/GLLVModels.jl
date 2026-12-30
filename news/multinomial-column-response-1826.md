- **`fit_multinomial_gllvm`: a one-column `Y` with as many rows as categories now fits
  (refs #1826).** The search read such a matrix as a one-hot table, and the fit came back with
  `loglik = -Inf` and `converged = false`. It now gives the same fit as the vector `vec(Y)`. A
  category code too large for an integer is an `ArgumentError`.
