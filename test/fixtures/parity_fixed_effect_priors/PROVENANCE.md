# Provenance: parity_fixed_effect_priors

Reference for `test/auto/test_fixed_effect_priors.jl` (twin of gllvmTMB `fixed_effect_priors()`).

- R package: gllvmTMB at commit c6a2bce (`R/fixed-effect-priors.R`; fits via `gllvmTMBcontrol(fixed_effect_priors = pri)`).
- `bin_x.csv`: scorecard dataset `bin_x` (binomial logit, p = 6, n = 200, K = 1, seed 122, shared slope 0.5 on x1), written by `docs/dev-log/parity-scorecard/sim_data.R`.
- `generate_reference.R`: fits `value ~ 0 + trait + x1 + latent(0 + trait | site, d = 1, unique = FALSE)` (binomial logit, `n_init = 1`, `se = FALSE`, no loading ridge) under two priors (default; intercept_scale 2, slope_scale 0.5, additional_variance 0.7).
- `reference.csv`: output of `Rscript generate_reference.R . reference.csv` (R 4.x on Totoro, 2026-12-06): MAP coefficients `b.t<j>`, `g.x1`, prior SDs, and the likelihood, prior and total optimisation negative log-likelihoods.

Coefficient name map: R `traitt<j>` is Julia `t<j>::(Intercept)`; R `x1` is Julia `x1`.
