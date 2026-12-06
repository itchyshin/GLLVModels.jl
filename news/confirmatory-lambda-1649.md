- **`confirmatory_lambda`: build a confirmatory loading-constraint matrix (refs #1649).**
  `suggest_lambda_constraint` and `suggest_lambda_constraints` build the
  lower-triangular, pin-top-one, and none scaffolds, and, on an ordinary
  Gaussian fit, the varimax, Wald, and profile retention conventions. Free
  cells are `NaN`. Pass the matrix to `fit_gaussian_gllvm` as
  `lambda_constraint`. The comparison helper's default stays the three
  scaffolds.
