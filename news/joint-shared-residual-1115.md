- **`fit_gllvm(Y; phylo, grouping, ...)`: `residual_mode = :shared` estimates one residual variance for all traits (refs #1115).** This is the residual layout of gllvmTMB's Gaussian fits; whether the two packages then give the same numbers has not been measured.
  The default stays one residual variance per trait, and default fits are unchanged.
