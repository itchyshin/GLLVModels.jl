- **`confirmatory_lambda`: build a confirmatory loading-constraint matrix (refs #1649).**
  `suggest_lambda_constraint` and `suggest_lambda_constraints` build the
  lower-triangular, pin-top-one, and none scaffolds. Free cells are `NaN`.
  Pass the matrix to `fit_gaussian_gllvm` as `lambda_constraint`. The
  varimax, Wald, and profile retention conventions are not in this slice.
