- **`confirmatory_lambda`: build a confirmatory loading-constraint matrix (refs #1649).**
  `suggest_lambda_constraint` and `suggest_lambda_constraints` build the
  lower-triangular, pin-top-one, and none scaffolds, and the varimax, Wald,
  and profile retention conventions on an ordinary Gaussian fit, on a
  within-unit Gaussian block, and on a repeated-measures `TwoLevelFit`.
  Free cells are `NaN`. Pass a unit matrix to `fit_gaussian_gllvm` as
  `lambda_constraint`, and a within-unit matrix to `fit_twolevel_gaussian`
  as `lambda_constraint_W`. On a fitted model the comparison helper's
  default is `varimax_threshold` and `wald_retention`, matching gllvmTMB
  0.9.1. Trait names and `d` alone still default to the three scaffolds.
