- **NaN or Inf in `Y` is refused by name on seven more fitters that take no `mask` (refs #1147).** The `ArgumentError`
  now gives the fitter, the number of bad cells and the first one, as `em_fa` already did. `em_fit_phylo`,
  `em_fit_phylo_squarem` and `fit_twolevel_gaussian` used to say only "matrix contains Infs or NaNs";
  `fit_coevolution_gaussian` spoke of a response without variation; `fit_lognormal_gllvm` named another fitter and
  another cell for Inf; `fit_precision_multivariate` and `fit_grouped_gaussian` named no cell. The new message holds for
  any real element type, `Matrix{Real}` included, and for `fit_precision_multivariate` also when `Y` is
  transposed, a view or sparse. Fits on finite data are unchanged.
