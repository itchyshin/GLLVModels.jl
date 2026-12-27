# After-task: extract_proportions(::GllvmFit) residual in the default denominator (2026-12-15)

Decision G9 (Q-F5P2-1), Shinichi 15 Dec.

- Default `extract_proportions(fit)` adds `σ_eps²` to the denominator unless `has_diag && K_W == 0` (already inside `sigma_y_site`). Docstring and `docs/src/postfit-extractors.md` corrected.
- R check: simulated p = 6, n = 200, K = 2 Gaussian data, centred; `gllvmTMB` `latent(0 + trait | site, d = 2, unique = FALSE)` gives `shared_unit` proportions 0.674639 0.641917 0.832414 0.949511 0.900430 0.800712 and a `residual` component; Julia `fit_gaussian_gllvm` default now gives the same (same optimum: sigma_eps 0.497888 vs 0.497887).
- Moved assertions: `test/test_extractors.jl` the two `extract_proportions(...) ≈ ones(...)` lines.
- Not covered: non-Gaussian families (no GllvmFit), `extract_proportions(::TwoLevelFit)` (already lists its own residual split).
