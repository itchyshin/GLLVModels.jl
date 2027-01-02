- **`fit_nb_gllvm_grouped`: a second start on the exact-gradient dense-BFGS route (refs #784).** The
  per-species (or grouped) NB2 fit now also runs, from the same initial point, the dense-BFGS route
  that `fit_nb_gllvm_grouped_cov` uses, and takes it when its log-likelihood is higher than the
  L-BFGS fit's by more than `1e-6` (a tie keeps the L-BFGS fit). If the L-BFGS fit failed or ended
  with a dispersion below `1e-6`, a second fit without either problem is taken whatever its
  log-likelihood. A second fit that failed or ended with a dispersion below `1e-6` is never taken.
  On `ade4::mollusc` (15 taxa × 163 sites, K = 2) the default fit had stopped at logLik −3129.5314
  with `converged = true`; it now reaches the −3121.16 that gllvmTMB reports. New keyword `routes`:
  `:both` (default), `:lbfgs` (L-BFGS route only) or `:exact` (dense-BFGS route only). The second
  start needs the log link and no `offset`, and is skipped when an explicit `optimizer` is given.
  With the default, a fit now costs both routes. This improves the local search but does not
  guarantee the global maximum.
