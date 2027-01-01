- **`fit_phylo_latent_poisson_gllvm`: `num_lv` alias for `d`, extractors and input checks (refs #2214).**
  The fit gains `loglikelihood`, `coef`, `dof` and `nobs`. These now raise `ArgumentError`:
  a `d` and `num_lv` that disagree; a Boolean rank, `iterations`, `newton_maxiter`, `g_tol`
  or `newton_tol`; negative `iterations`; `newton_maxiter` below 1; a non-finite or
  non-positive `newton_tol`; a non-finite or wrongly sized `start`; and a `Y` with no traits
  or no observations. Some of these give a correct answer on `main` today: `d = true` fits
  rank 1, and negative `iterations` evaluates the fit at the start.
