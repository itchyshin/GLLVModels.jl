- **`fit_gaussian_gllvm` with `has_phy_unique` always tries a second start.** Some fits ended
  at a worse solution and still reported convergence, in one case 19.29 log-likelihood units
  below the one gllvmTMB finds. The fitter now always runs once more from a start built from
  the trait means, and keeps that result only when its log-likelihood is higher. The
  log-likelihood never goes down; the estimates change where a better solution is found.
  Small models take about 40% longer (a few milliseconds with 4 traits). `optimizer_info`
  lists the extra run as a `:phy_saddle_escape` stage. Fits with `X_lv` take another path and
  are not affected (#2067).
