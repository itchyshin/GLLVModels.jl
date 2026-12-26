# Zero-truncated NB1, first slice

Done: marker, Laplace marginal wrapper, shared-`φ` fitter, `fit_gllvm` route, hand-derived score, Fisher and observed weights (checked against ForwardDiff and against the truncated pmf), docs entries, an R-generated fixture and a parity plus recovery test.

Not done, in order of value: per-trait `φ` (the twin's NB1 route is per-trait `log_phi_nbinom1`); a Laplace breakdown guard like `TRUNCNB2_LAPLACE_EIGMIN_FLOOR`; post-fit extractors (`predict`, `residuals`, `getLV`, `simulate`); `confint`; the R bridge and `@formula` routes; a fitted R twin, which needs gllvmTMB to accept `truncated_nbinom1()`.

Rose: the claim is density-level parity with the R constructor's formulas and agreement with an R maximum-likelihood fit of the independent model. It is not a gllvmTMB fit comparison; the R fitter refuses the family.
