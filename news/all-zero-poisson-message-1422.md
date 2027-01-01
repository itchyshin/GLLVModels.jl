- **The warning for an all-zero Poisson response agrees with the fit (refs #1422).** When every observed count of every
  species is zero, the fit reports `converged = false`, but the warning still said that `converged = true` does not mean
  the intercepts are identified. It now says that the fit is reported as not converged. A Poisson fit with adaptive
  quadrature (`aghq`) still reported `converged = true` for such data; it now reports `false` too, with the same
  estimates. When only some species are all zero, the text and the flag are as before.
