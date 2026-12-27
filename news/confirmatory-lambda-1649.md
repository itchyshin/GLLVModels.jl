- **`confirmatory_lambda`: build a confirmatory loading-constraint matrix (refs #1649).**
  `suggest_lambda_constraint` and `suggest_lambda_constraints` build the
  lower-triangular, pin-top-one, and none scaffolds, and the varimax, Wald,
  and profile retention conventions on an ordinary Gaussian fit, on a
  within-unit Gaussian block, and on a repeated-measures `TwoLevelFit`.
  Free cells are `NaN`. Pass a unit matrix to `fit_gaussian_gllvm` as
  `lambda_constraint`, and a within-unit matrix to `fit_twolevel_gaussian`
  as `lambda_constraint_W`; the `TwoLevelFit` keeps its pins, so `aic`/`bic`,
  the Wald routes and the bootstrap refits treat pinned loadings as fixed. On a fitted model the comparison helper's
  default is `varimax_threshold` and `wald_retention`, matching gllvmTMB
  0.9.1. Trait names and `d` alone still default to the three scaffolds.
  On a `TwoLevelFit` the Wald route no longer decides `hessian_pd` by the sign
  of an eigenvalue that is zero in exact arithmetic. Directions that leave
  both covariances unchanged (a tier with more loading and unique parameters
  than covariance entries) are taken out analytically. Which of the other
  directions the data determine is decided by a fixed cut, not by the
  gradient left at the fit (which is rounding, so the same fit could gain or
  lose standard errors with the BLAS kernel or a relative 1e-12 change of the
  data): with loadings in units of each trait's total standard deviation and
  unique variances on the log scale, a direction counts as determined when
  its curvature exceeds 1e-3. The number is this package's own choice, set
  from measured fits; the literature gives no accepted cut. Where the
  optimiser stopped is rounding too, so a unique variance counts as at zero
  when setting it to exactly zero lowers the log-likelihood by at most 5e-4
  (not by its value, and not by an eigenvector), and unless every direction
  is determined by a wide margin the curvatures are taken at the stationary
  point next to the fit, reached by Newton steps along every direction with
  a curvature above half the cut. Quantities that depend on a direction
  below the cut, and the standardised loadings of a trait whose unique
  variance is at zero, get `NaN` standard errors and are not pinned, the
  others keep theirs, and `hessian_pd = false` is kept for a curvature that
  is negative by more than the accepted error. Whether a quantity depends on
  an exactly flat direction is judged in the variances themselves, not their
  logarithms, so a fit that stopped at the end of a flat curve (one unique
  variance of an over-parameterised tier at zero) gets `NaN` for every loading
  of that tier, as a fit that stopped inside the curve does. A fit with
  `converged = false`, or that is not next to a stationary point (the
  log-likelihood there differs from the fit's by more than 5e-4), gets no
  Wald standard errors and no pins. A converged fit with every direction
  determined by a wide margin gives the same numbers as before. A level with
  two or more factors whose tier has an exactly flat direction (for example
  pins that leave a factor two free loadings) gets `NaN` for every entry: the
  varimax rotation is computed from loadings that move along that direction.
  A standard error computed with
  a unique variance at zero is conditional on that variance staying at zero,
  as in gllvmTMB. On a level with two or more factors such numbers were
  measured to be up to several times too small, so every entry of that level
  gets `NaN`; on a level with one factor they are kept unless the boundary is
  weakly held (the likelihood falls slowly as the variance is raised) and
  that would make the standard error more than 10 percent too small. The
  rules are cautious: they can also remove a standard error that would have been
  usable, above all when a unique variance is small but not zero (2 of 90
  simulated healthy data sets lost theirs this way). The
  note of the suggestion says which of these rules removed numbers, except for
  the loading of a trait whose own unique variance is at zero on a level with
  one factor. A fit
  made with `center = false` is judged on the likelihood it maximised (mean
  held at 0) instead of getting `NaN` everywhere. A pinned two-level fit uses the
  same extra starts, and the same rule for which run is returned, as a fit
  without pins.
