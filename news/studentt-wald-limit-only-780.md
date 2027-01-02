- **Student-t Wald intervals at the Gaussian limit of `ν` need a finished search (refs #780).**
  A fit with an estimated `ν` above 1e6 keeps its Wald intervals and `vcov` only when that limit
  is the only reason for `converged = false` (`fit.limit_only`). One that also stopped before
  the optimiser finished, for example at the iteration limit, or whose scale collapsed, now
  raises `ArgumentError`, as other fits that did not converge do. Estimates are unchanged.
