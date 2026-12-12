# After Task: Proposed parity rows for kernel, animal, phylo scalar, and residual split

## 1. Goal

Find exported user-facing features that exist in both gllvmTMB and GLLVModels.jl and have no row in `docs/dev-log/parity-scorecard/rows.tsv` on `claude/parity-scorecard-1202`, then pin up to six deterministic ones with the scorecard comparator.

## 2. Implemented

Six numeric R-versus-Julia pins, fixtures, and a proposed-row file. No source change. `rows.tsv` was not edited.

Proposed rows, all PASS under `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)` for coefficients and covariance entries, and `|a-b| <= 1e-6 + 1e-6*max(|a|,|b|)` for logLik:

| row_id | max \|Δ\| | quantity |
| --- | --- | --- |
| str_kernel_indep | 1.1972351920963575e-6 | beta_3 |
| str_kernel_scalar | 7.676841066173168e-7 | beta_2 |
| str_kernel_dep | 3.093124570918704e-7 | beta_1 |
| str_animal_dep | 3.093124570918704e-7 | beta_1 |
| str_phylo_scalar | 5.823179494157671e-8 | beta_1 |
| ext_extract_residual_split | 9.685149756633038e-7 | sigma2_e_1 |

`animal_indep` matched the kernel_indep R file. `animal_scalar`, `phylo_scalar()`, and `kernel_scalar()` matched their canonical R files and are checked inside those tests.

## 3a. Decisions and Rejected Alternatives

`scalar(0 + trait | unit)` and `indep(0 + trait | unit, common = TRUE)` with `cluster = "unit"` both returned logLik `-36.2120284761432`, three `theta_diag_species` parameters, and unequal diagonals `0.3716042953322699`, `0.1974442810991114`, `0.3274941668685957`. `common = TRUE` was not applied. That case is recorded in `scalar_cluster_decision.csv` and is not asserted.

`kernel_unique`, `animal_unique`, and `phylo_unique` were not fitted. Julia's formula recognizer rejects standalone `kernel_unique` and points at `kernel_latent(..., unique = true)`. R documents those names as deprecated `indep` aliases.

`extract_Sigma_B` and `extract_Sigma_W` are soft-deprecated wrappers of `extract_Sigma`, which already has scorecard row `ext_extract_Sigma`. Their two-level values are inside the residual-split pin (`SB_*`, `SW_*`) and are not separate proposed rows.

`fit_animal_dep_gllvm` is a different estimand from gllvmTMB `animal_dep`. The pin uses `fit_kernel_dep_gllvm`.

## 4. Files Touched

- `test/fixtures/parity_new_rows_cursor_1206/generate.R` and generated CSV/PROVENANCE fixtures.
- `test/auto/test_parity_new_rows_cursor_1206.jl`.
- `docs/dev-log/parity-scorecard/proposed-rows-cursor-1206.tsv`.
- `docs/dev-log/check-log.md`.
- This after-task report.

No `src/` edit. No `rows.tsv` edit. No workflow, guard, or `CLAIMS.tsv` edit.

## 5. Checks Run

Julia 1.10.10. `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `JULIA_NUM_THREADS=4`.

- `julia --project=. --startup-file=no -e 'include("test/auto/test_parity_new_rows_cursor_1206.jl")'`: 118 passed, 0 failed, 28.3s.
- `include("test/test_kernel_indep.jl")`: 10 passed, 0 failed, 17.2s.
- `include("test/test_kernel_dep.jl")`: 10 passed, 0 failed, 6.9s.
- `include("test/test_twolevel.jl")` under `--project=.` stops because StableRNGs is only in `test/Project.toml`. Re-run in a temp env after `Pkg.develop` of this package plus `Pkg.add` of StableRNGs and ForwardDiff: 134 passed, 0 failed, 25.6s.

R fixtures: R 4.3.3, gllvmTMB 0.9.1 git `79f276a56ed3c2c48fadc38c96e6e0feb514a668`, TMB 1.9.25, `TMB::openmp(1)`. Recorded in `PROVENANCE.txt` (generated 2026-12-06 19:56:17 UTC). GLLVModels base at branch creation: `dc132ec95`. Scorecard branch glanced: `claude/parity-scorecard-1202` at `6ff971800` (136 data rows). Full `Pkg.test` was not run.

## 6. Tests of the Tests

The new test refits Julia from the saved Y, K, and groups. It does not read a saved Julia dump. Alias files that are byte-identical to the canonical R output are checked against the same Julia fit.

## 7a. Issue Ledger

No ledger row was moved. Proposed statuses live only in `proposed-rows-cursor-1206.tsv`.

## 8. Consistency Audit

No public API, default, or tolerance was changed. The near-zero `sigma2_e_3` (R `1.080978160238784e-7`, absolute difference about `1.08e-7`) passes the written comparator. Its scorecard-style relative difference `diff/max(scale, 1e-6)` is about 0.108 because both sides are below `1e-6`. That display ratio is not a failure of the absolute rule. Rose release gate was not run; this is not a release.

## GitHub Issue Maintenance

No issue created or commented. Draft PR references #1649.

## 9. What Did Not Go Smoothly

`test/test_twolevel.jl` cannot load under `julia --project=.` because StableRNGs is a test-environment dependency. The neighbour run used a temporary project. `scalar()` on the cluster slot did not honour `common = TRUE`; left as a decision, not a code change.

## 11. Team Learning

gllvmTMB `animal_dep` and `kernel_dep` share `fit_kernel_dep_gllvm`. `fit_animal_dep_gllvm` is a different model.

## 12. Cross-Product Coverage

R values come from gllvmTMB `main` `79f276a`. Julia values are refit in the test. DRModels.jl #1689 was glanced only; it is a different package's scorecard.
