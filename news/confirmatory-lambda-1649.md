- **`confirmatory_lambda`: build a confirmatory loading-constraint matrix (refs #1649).**
  `suggest_lambda_constraint` and `suggest_lambda_constraints` build the
  lower-triangular, pin-top-one, and none scaffolds, and the varimax, Wald,
  and profile retention conventions on an ordinary Gaussian fit, on a
  within-unit Gaussian block, and on a repeated-measures `TwoLevelFit`.
  Free cells are `NaN`. Pass a unit matrix to `fit_gaussian_gllvm` as
  `lambda_constraint`, and a within-unit matrix to `fit_twolevel_gaussian`
  as `lambda_constraint_W`. The comparison helper's default stays the three
  scaffolds.
