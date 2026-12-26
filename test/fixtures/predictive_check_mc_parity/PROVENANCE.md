# predictive_check Monte Carlo parity fixture (row ext_predictive_check)

Used by `test/auto/test_predictive_check_mc_parity.jl`. Random streams differ
between R and Julia, so the fixture holds summaries of R's simulated replicates,
not draws.

## Files

- `y_poisson.csv`: the data, 4 traits (rows) by 80 units (columns), counts.
  Made by `make_r_reference.R` with `set.seed(1)`: loadings 0.8, 0.5, -0.6, 0.3,
  intercepts 0.5, 1, 0.2, 0.8, one latent score per unit drawn from N(0, 1).
- `r_fit.csv`: R's fitted beta (4), diag(Lambda Lambda^T) (4) and the objective.
- `r_observed.csv`: observed mean, sd and zero fraction per trait.
- `r_sim_summary.csv`: for each seed 1 to 10, trait and statistic, the mean and
  SD over 200 replicate data sets of the statistic, and the two-sided p-value of
  the observed statistic (same formula as `GLLVModels.predictive_check`).
- `make_r_reference.R`: the generator. It rewrites all four CSV files.

## Provenance

- R 4.6.1, gllvmTMB 0.8.0 (a local source build with no git commit recorded),
  TMB 1.9.25, run on Totoro with `OPENBLAS_NUM_THREADS=1`.
- Model: `y ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE)`,
  `family = poisson()`. `unique = FALSE` is the loadings-only model, which is
  what `fit_poisson_gllvm(Y; K = 1)` fits. The 0.8.0 default is `unique = TRUE`.
- Replicates: `simulate(fit, nsim = 200, seed = s, condition_on_RE = FALSE)`,
  so latent scores are new for each replicate, as in `GLLVModels.simulate`.
- Running the generator twice gave identical files (SHA-256 of
  `r_sim_summary.csv` 5bf6265346e50c15e8530862f9971ef6324cb945cedfb70d467afb636f708da4).
- R and Julia fits agree to 6e-6 (beta) and 4e-6 (diag Lambda Lambda^T) here.
