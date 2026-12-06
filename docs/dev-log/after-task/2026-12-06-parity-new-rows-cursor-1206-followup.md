# After Task: Follow-up pins for the #1684 new-row inventory

## 1. Goal

Pin the deterministic inventory items from draft #1684 that did not yet have their own proposed row, then look again for both-package features with no scorecard row.

## 2. Implemented

Eight additional proposed rows, all PASS under the scorecard comparator. No `src/` change. `rows.tsv` was not edited.

| row_id | max \|Δ\| | quantity |
| --- | --- | --- |
| str_animal_indep | 1.1972351920963575e-6 | beta_3 (R file identical to kernel_indep) |
| str_animal_scalar | 5.823179494157671e-8 | beta_1 (R file identical to phylo_scalar) |
| str_kernel_scalar_alias | 7.676841066173168e-7 | beta_2 (R file identical to kernel_scalar) |
| str_phylo_scalar_alias | 5.823179494157671e-8 | beta_1 (R file identical to phylo_scalar) |
| ext_extract_Sigma_B | 1.0342644429783832e-7 | loglik |
| ext_extract_Sigma_W | 9.460660409521537e-7 | Sigma_2_2 |
| ext_link_residual | 8.881784197001252e-16 | nbinom2_log |
| str_gaussian_reml | 1.4630709578855594e-6 | LL_1_1 |

Skipped, as the brief required: `scalar()` / `indep(common=TRUE)` on `cluster="unit"`, and `kernel_unique` / `animal_unique` / `phylo_unique`.

## 3a. Decisions and Rejected Alternatives

No comparator failure on an asserted row. `link_residual` for the lognormal family returns 0 in R and has no Julia method, so that case is not in the pin. `jonly_va` and `jonly_aghq` already exist and were not given a second row, even though gllvmTMB 0.9.1 has `integration="va"` and `aghq=`. `miss_column_coef` (PR #1667) still says Julia has no export; `fit_gaussian_random_slope` exists and was left alone.

## 4. Files Touched

- `test/fixtures/parity_new_rows_cursor_1206/generate_followup.R` and its CSV/PROVENANCE outputs.
- `test/auto/test_parity_new_rows_cursor_1206.jl`.
- `docs/dev-log/parity-scorecard/proposed-rows-cursor-1206.tsv`.
- `docs/dev-log/check-log.md`.
- This after-task report.

## 5. Checks Run

Julia 1.10.14. `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `JULIA_NUM_THREADS=4`.

- `include("test/auto/test_parity_new_rows_cursor_1206.jl")`: 166 passed, 0 failed, 35.1s.
- `include("test/test_kernel_indep.jl")`: 10 passed, 0 failed, 17.3s.
- `include("test/test_kernel_dep.jl")`: 10 passed, 0 failed, 7.0s.
- `include("test/test_twolevel.jl")` in `/tmp/twolevel-env` after developing this repo and adding StableRNGs and ForwardDiff: 134 passed, 0 failed, 25.7s.

R fixtures: R 4.3.3, gllvmTMB 0.9.1 git `79f276a56ed3c2c48fadc38c96e6e0feb514a668`, TMB 1.9.25. Full `Pkg.test` was not run.

## 6. Tests of the Tests

Alias and animal rows re-read the R CSVs from `generate.R` and refit Julia. `extract_Sigma_B` / `extract_Sigma_W` refit the saved two-level `Y`. REML refits `Y_reml.csv`. `link_residual` calls the Julia function on the same family, link, mean, and dispersion that the R helper saw.

## 8. Consistency Audit

No public API, default, or tolerance was changed. Rose release gate was not run.

## 9. What Did Not Go Smoothly

`extract_loadings(..., rotate = FALSE)` is not the gllvmTMB argument; the follow-up script uses `rotate = "none"`. REML fixed effects are `coef()`, not `b_fix` in `opt$par`.
