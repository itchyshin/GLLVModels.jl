# After Task: Unit-tier and cluster-slot scalar / unique pins for #1684

## 1. Goal

Move the remaining PARTIAL part of draft #1684 (unit-cluster scalar/unique variants and the standalone `*_unique` spellings) toward MATCH with a real R reference, without editing scorecard CSVs or existing pins.

## 2. Implemented

Ten new proposed rows, all PASS under the scorecard comparator, in `docs/dev-log/parity-scorecard/proposed-rows-cursor-1207.tsv`. No `src/` change.

| row_id | max \|Δ\| | quantity |
| --- | --- | --- |
| str_indep_unit_tier | 6.916752492980294e-7 | S_3_3 |
| str_indep_common_unit_tier | 1.9104939741332316e-8 | sigma_eps |
| str_scalar_unit_tier | 1.9104939741332316e-8 | sigma_eps |
| str_unique_unit_tier | 6.916752492980294e-7 | S_3_3 |
| str_unique_common_unit_tier | 1.9104939741332316e-8 | sigma_eps |
| str_indep_cluster_slot | 3.4204866827813873e-8 | S_3_3 |
| str_unique_cluster_slot | 3.4204866827813873e-8 | S_3_3 |
| str_kernel_unique | 1.1971910409136477e-6 | beta_3 |
| str_animal_unique | 1.1971910409136477e-6 | beta_3 |
| str_phylo_unique | 1.1971910409136477e-6 | beta_3 |

## 3a. Decisions and Rejected Alternatives

Not asserted: `scalar`, `indep(common=TRUE)` and `unique(common=TRUE)` on the cluster slot. R 0.9.1 keeps three free `theta_diag_species` there (the `common` tie is only applied to `theta_diag_B` / `theta_diag_W` in `fit-multi.R`), so the loglik is -36.21202847614322 (same as non-common). Julia pools, loglik -36.45852872467377. Asserting equality would pin an R behaviour that contradicts the documented meaning of `common = TRUE`.

The R-side finding is tracked in itchyshin/gllvmTMB#2083. No new issue was filed from this repo.

## 4. Files Touched

`test/auto/test_parity_unit_cluster_cursor_1207.jl`, `test/fixtures/parity_new_rows_cursor_1206/generate_unit_cluster.R` plus its CSV and `PROVENANCE_unit_cluster.txt` outputs, `docs/dev-log/parity-scorecard/proposed-rows-cursor-1207.tsv`, `docs/dev-log/check-log.md`, this report. Existing 1206 pins and fixtures are unchanged.

## 5. Checks Run

Julia 1.10.14, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4`. See the PR comment for counts. Full `Pkg.test` not run.

## 8. Consistency Audit

No public API, default or tolerance changed. Rose release gate not run.
