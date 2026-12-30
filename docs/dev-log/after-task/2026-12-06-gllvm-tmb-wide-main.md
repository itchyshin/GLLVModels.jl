# After-task: gllvmTMB main pins for miss_gllvmTMB_wide

> Note added when this was merged (2026-12-25). `gllvm_tmb_wide` is private: it is not exported and is not in the README.

Date: 2026-12-06. Branch: `cursor/parity-1205-miss-gllvmtmb-wide-fa07`. Follow-up on draft PR #1669. No new branch.

## Claim

The Gaussian default of `gllvmTMB_wide`, the same model written with `traits()`, a trait-specific covariate on that Gaussian model, and loadings-only Poisson and binomial models (with and without a trait-specific covariate) match gllvmTMB main under the scorecard comparator. The public `gllvm_tmb_wide` wrapper is unchanged.

## What landed

- `test/fixtures/gen_gllvm_tmb_wide_main.R` re-fits gllvmTMB at `79f276a56` (0.9.1).
- `test/fixtures/gllvm_tmb_wide_main.toml` and the simulated CSVs it names.
- `test/test_gllvm_tmb_wide_parity.jl` gains a testset that reads that fixture.

The 0.7.1 section of `ns_gauss_w1_p1.toml` is untouched. The namespace twin still reads it.

`gllvm_tmb_wide` still accepts only a complete Gaussian matrix and `d`. `traits()`, `X`, Poisson and binomial are compared by calling fitters that already implement those models:

- Gaussian intercepts, `d = 2`, unique variances, Q7 residual: `gllvm_tmb_wide`. The `traits()` fit on the same matrix is the same fit.
- Gaussian trait-specific slope: `fit_gaussian_pervar_gllvm` with a complete design (intercept column and slope column per trait) and the Q7 `fixed_residual_sd`.
- Poisson and binomial, `unique = FALSE`, `d = 1`: `fit_poisson_gllvm` and `fit_binomial_gllvm`.
- The same two families with one trait-specific covariate: `fit_gllvm_speciescov`.

## What did not land

A Julia `traits()` helper. Dispatch of `family`, `X`, weights, `phylo_vcv`, `REML` or missing cells through `gllvm_tmb_wide`. The default `gllvmTMB_wide` Poisson or binomial call (`unique = TRUE`). Standard errors. Any other family. No `src/` edit.

## Tests

Julia 1.10.14. `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4`.

`julia --project=. --startup-file=no -e 'include("test/test_gllvm_tmb_wide_parity.jl")'`: 348 passed, 0 failed.

`julia --project=. --startup-file=no -e 'include("test/test_namespace_gaussian_w1_p1.jl")'`: 77 passed, 0 failed.

Aqua, JET, and `test/runtests.jl` were not run.

## R pin

gllvmTMB 0.9.1 at `79f276a56ed3c2c48fadc38c96e6e0feb514a668`, R 4.6.2 (2026-10-29), `TMB::openmp(1)`. Seed 1206 for the simulated series. The 200×6 Gaussian series reuses `ns_gauss_p1_data.csv`.

Scorecard comparator held. Largest new gap is an entry of ΛΛ' on the binomial covariate fit: absolute difference 1.893e-6, relative difference 2.430e-5.

## Rose verdict

Rose verdict: PASS WITH NOTES — the new numbers are pinned against existing fitters; `gllvm_tmb_wide` still refuses `traits()`, covariates and non-Gaussian families; `unique = TRUE` Poisson and binomial, weights, phylogeny, REML, missing cells and standard errors are not pinned; Aqua, JET and the full suite were not run.
