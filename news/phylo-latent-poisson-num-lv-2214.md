- **`fit_phylo_latent_poisson_gllvm`: `num_lv` alias for `d`, extractors and input checks (refs #2214).**
  The fit gains `loglikelihood`, `coef`, `dof` and `nobs`. A `d` and `num_lv` that disagree,
  Boolean ranks or limits, `newton_maxiter = 0`, non-finite or non-positive `newton_tol`,
  and non-finite or wrongly sized starts now raise `ArgumentError`.
