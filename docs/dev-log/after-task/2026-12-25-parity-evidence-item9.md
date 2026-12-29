# After task: R parity evidence (item 9 of the 25 December decisions)

Date: 2026-12-25. Refs #1607, #1968, #1649, #1653, #1279, #837 and #829.

## What changed

- **One new option for users (#1279, contains #1115).** `fit_gllvm(...; grouping, phylo, residual_mode = :shared)` fits one residual variance for all traits. The default is unchanged.
- **Receipt for `extract_phylo_signal` (#1279).** R and Julia were run again on commit 8fc27f7547. Every compared number equals the first run. The tool gets `--allow-later-source` for `--check`: it accepts the receipt as a dated record after `src` changes. Without it the check would fail on the first later change to `src`.
- **Guard for the P1 scripts (#1653, with the two commits of #1647).** Scripts whose sha256 is stored in a record keep main's bytes. The test holds each of the five against its record.
- **Oracle build receipt (#1968)** and **wrong-close guard on `ready_for_review` (#1607)**: as in the pull requests.
- **Scorecard (#1649).** The records of 3, 4, 15 and 16 December and those of 5, 6, 7 and 22 December are now in one folder, with one harness and a fresh run.
- **Julia-only exports (C6, #837).** The export list holds 567 names (499 before). A last step in the parity workflow checks it.
- **Ordinal and iSDM headline rows (#829).** Both receipts come from a new run at the polished point. Both rows now need the gradient record (`convergence_parity`) to bind.

## Workflow changes

- `wrong-close-guard.yml`: `ready_for_review` added to the `pull_request` types.
- `true-parity-check.yml`: five more path triggers (`tools/test_core070_namespace_3_p1_receipts.py`, the two C6 tools, `tools/parity_ledger.py`, `src/GLLVModels.jl`); two more Python checks (the tests and the `--check` of the namespace-3 receipt); as last steps `julia-actions/cache@v2` and the C6 check, which installs the package. No new job.

## Evidence

Totoro (Linux x86_64), Julia 1.10.12 and 1.13.1, `--check-bounds=yes`, one process per file, on 8fc27f7547.

- 26 test files on each version, all exit 0: the changed files, the files that name a changed function, and `test_diagnostics.jl`, `test_postfit_tables.jl`.
- On the later tree, both versions: the guard test, the news test, the new `:shared` test, the pin test, the C6 check and the C6 tests. All exit 0.
- Documenter build on Julia 1.10.12: exit 0.
- `family/ORDINAL-LOGIT-RSZ` binds: logLik 4e-11, loadings product 9.8e-7 and thresholds 1.8e-7 apart; gradients 4.7e-7 (R) and 8.5e-6 (Julia).
- `isdm/ISDM-HEADLINE-RSZ` does not bind: all numbers are inside their tolerances, but Julia stops at gradient 1.034e-5 and the limit is 1e-5.
- Scorecard: 249 rows on Julia 1.13.1 and gllvmTMB 72c6844db. PASS 201, FAIL 7 (198 and 11 on 22 December). `ext_slope_sd_ci` and its second dataset are not scored: they need the fitter of open PR 2065. Details in `docs/dev-log/parity-scorecard/DECISIONS.md`.

After an independent review, on 44674e0a90 (docs, one test and one record text; no change to `src`):

- `precision-bridge-development.md` still said that the joint route has trait-specific residuals only. It now shows `:shared`, and the code on the page was run on Julia 1.10.12.
- No test needed a finite interval from a `:shared` joint fit. `test_joint_residual_mode_public_1279.jl` now does, and compares the fixed-effect standard errors of the two routes. With `residual_mode` dropped from the interval objective, the post-fit objective or the interval targets, it fails (Julia 1.10.12).
- Both Julia versions, all exit 0: that file, `test_joint_phylo_grouped_fit`, `test_extract_phylo_signal_joint`, `test_docs_snippets_734_738`, the news, file-assignment, guard and pin tests, the C6 check and its tests.
- Documenter build on Julia 1.10.12: exit 0.

## Limits

- This branch needs a merge commit. A squash would drop 8fc27f7547, which the receipts name and which must stay an ancestor.
- C6 is not met. `spde_gaussian_marginal_loglik` has no decision, because the tutorial shows it to users while its class says internal. That is for the maintainer (#831).
- Each later export needs the C6 files refreshed, which needs a local gllvmTMB clone.
- A change in a docstring or a docs page alone can change a C6 decision, and does not start the workflow.
- The seed and limits of the `extract_phylo_signal` contract cite an approval of 13 November 2026. No record of it was found. The case map now says that the approval is relayed and unconfirmed.
- `test/parity/test_current_oracle_registry.py` has one failing test, the same one as on the base commit a53f035646.
- #829 stays open: `source_ids` is not mandatory on context receipts, and the admission-only kind has no case-id rule.
- The scorecard covers `src/` at 8fc27f7547. Changes landed after that are not covered.
- The full suite was not run.
