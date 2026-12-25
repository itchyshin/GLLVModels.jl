- **`confint` on the non-Gaussian families: Ctrl-C now stops the call, and errors that were hidden are reported (#774).**
  Every objective evaluation and every profile or bootstrap refit ran in a `catch` that also caught
  Ctrl-C, so an interrupted call carried on and could return `NaN` limits. The interrupt now stops the
  call, also when it lands inside a refit or an inner mode search. The family fitters stop in the same
  way (refs #1718), and so do the Gaussian profile intervals, the derived-quantity intervals and the
  repeatability intervals. Not covered: the phylogenetic, co-evolution and missing-predictor fitters,
  fits with `grouping` terms, the Gaussian random-slope and unit-level unique-variance fitters, the
  score-uncertainty bootstrap (`ordination_uncertainty`), refits with a confirmatory loading held fixed
  (`loading_profile`, and some fits in `suggest_lambda_constraint`), the standard-error status in
  `summary(fit, Y)`, `sanity_multi`, `profile_cross_rho` and `bootstrap_temporal`, where Ctrl-C can still
  be taken for a failed evaluation. With `parallel = true` on Julia 1.10,
  a bootstrap ends only when the other threads have finished their replicates. Any other
  error still counts as a failed evaluation, so no interval changes. The result of `confint(fit, Y)`,
  `confint_speciescov`, `confint_fourthcorner`, `confint_rrr`, `confint_constrained`,
  `confint_spde_latent` and `confint_lv_effects` has a new last field `first_error`: `nothing`, or the
  message of the first such error. When there was one, the call gives one warning with the number of
  errors. `vcov(fit, Y)` gives the same warning. Code that compares the whole result with a fixed set of
  fields needs the new field added.
