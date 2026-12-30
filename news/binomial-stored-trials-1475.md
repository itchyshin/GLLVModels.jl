- **A Binomial fit remembers its trial counts.** `fit_binomial_gllvm` and
  `fit_binomial_gllvm_va` now keep the trial counts `N` on the fit (`fit.trials`), and
  `getLV`, `predict`, `residuals`, `simulate`, `ordination`, `ordination_uncertainty`,
  `latent_score_sd`, `link_residual`, `sigma_y_site`, `confint` and `confint_lv_effects`
  use them when you give no `N`. Before, these calls assumed one trial per cell, so for a
  fit made with several trials `getLV` returned wrong scores and `simulate` drew only 0s
  and 1s, without a warning. A call on fewer or other sites still works: a trait's count is
  reused when it is the same at every training site (one trial per cell included). When the
  counts differ between sites, such a call now asks for `N` instead of assuming one trial.
  Results of calls that pass `N`, and of fits with one trial per cell, do not change
  (#1475).
