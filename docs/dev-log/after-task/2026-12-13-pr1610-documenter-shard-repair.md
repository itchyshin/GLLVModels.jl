# After Task: PR #1610 Documenter and shard repair

## Goal

Make the ready PR #1610 Documenter job and Julia shards 2/8 and 3/8 fail only if a real remaining defect exists, without weakening tests or rewriting history.

## Implemented

`fit_quadratic_gllvm`'s docstring is attached to that function again. The #1244 helpers had been inserted between the docstring and the function, so the docstring bound to `_quadratic_veto_converged_below_nested` and Documenter (`warnonly = false`) reported no docs for `fit_quadratic_gllvm` plus an unresolved `@ref`. The helpers now sit above the docstring. The docstring also states the detection-only nested-linear veto.

The same commit listed `test_k0_refusal_1146.jl` in `_shard_include` and in the 4-way shard table, and claimed that file in the check log. The file is not in the tree, and this PR does not implement that refusal. Both references are removed. The 8-way table never listed the file, so include position 579 used the position rule and landed in shard 3/8. Shard 2/8 runs `test/auto/test_test_file_assignment.jl`, which requires every listed include to exist on disk.

## Mathematical Contract

Unchanged from the #1244 detection-only rule already on this branch. After `fit_quadratic_gllvm`, `converged` is set false when the quadratic Laplace log-likelihood is finite and strictly below the nested linear `fit_gllvm` log-likelihood at the same family and `K` (`D = 0`). Parameters are not replaced. A non-finite nested log-likelihood leaves `converged` as the optimiser reported it. This is a convergence flag, not a change to the quadratic Laplace objective (Niku et al. quadratic response; the Laplace marginal is the package's existing one).

## Files Changed

- `src/families/quadratic.jl` — move the two helpers above the public docstring; state the veto in that docstring.
- `test/runtests.jl` — drop the missing `test_k0_refusal_1146.jl` include and its 4-way shard-table entry.
- `docs/dev-log/check-log.md` — record this repair and remove the check-log line that cited the missing file.
- `docs/dev-log/after-task/2026-12-13-pr1610-documenter-shard-repair.md` — this report.
- `AGENTS.md` — phase-snapshot line only.

## Tests Added

No new test file. The regression is the existing assignment test, which failed before this change and passes after it.

- Before: `test/auto/test_test_file_assignment.jl` — 1901 passed, 1 failed, 0 errored. The failure was `f in files` for `"test_k0_refusal_1146.jl"` at line 30 (same assertion as CI shard 2/8).
- After: that testset 1900 passed, 0 failed (one fewer listed file); auto shard assignment 45 passed, 0 failed.
- `test/test_quadratic_nested_converged_1244.jl`: 6 passed, 0 failed, 41.0s. A separate call of `_quadratic_nested_linear_loglik` on a 4×12 Poisson matrix returned a finite log-likelihood (`-84.798`), so the nested reference is not swallowed by the `try`/`catch`.

## Benchmark Numbers

Benchmarks: N/A — no hot-path change. The edit moves two existing functions and deletes a dangling test-file name. The extra nested `fit_gllvm` inside `fit_quadratic_gllvm` was already on this branch.

## R-Parity Verdict

Parity: N/A — this repair does not change the Gaussian marginal, profile-out, init, or CI machinery. The quadratic veto remains a Julia convergence flag awaiting Shinichi's sign-off; it is not an R `gllvmTMB` parity claim.

## JET / Allocs / Aqua Verdicts

- JET: not run — docstring placement and a test-list edit; no new numeric kernel.
- Allocs: not run — same reason.
- Aqua: not run — `Project.toml`, exports, and dependencies were not changed. `Pkg.instantiate` on Julia 1.13.5 rewrote nothing that remained in `git status` after the docs `Project.toml` path source was restored.

## Local checks

Julia 1.13.5 (CI's Documenter and PR shards use Julia 1; the recorded CI shards were 1.13.4). `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`.

- Assignment test, before the edit: 1901 passed, 1 failed.
- Assignment test, after: 1900 passed, 0 failed; auto shard assignment 45 passed, 0 failed.
- Quadratic veto test: 6 passed, 0 failed, 41.0s.
- `GLLVM_DOCS_DEPLOY=false julia --project=docs docs/make.jl`: exit 0. ExpandTemplates and CrossReferences completed (those were the CI errors `:docs_block` and `:cross_references`). VitePress build completed. `warnonly = false` was left as set in `docs/make.jl`.
- `python3 tools/check_reader_surface.py --landing-contract`: `LANDING_CONTRACT_PASS`, 22 source files.
- `python3 tools/check_reader_surface.py --rendered docs/build/1`: `READER_SURFACE_PASS`, 36 pages. The rendered `api` page includes `GLLVModels.fit_quadratic_gllvm` and the nested-linear veto sentence.

Full shards 2/8 and 3/8 were not re-run. CI's shard 2 summary was 6865 passed, 1 failed, 5 broken, and the only failure was the assignment assertion above. CI's shard 3 summary was 4236 passed, 0 failed, 1 errored, 4 broken, and the only error was `SystemError` opening `test/test_k0_refusal_1146.jl` from `_shard_include` at `test/runtests.jl:1210`.

## Stale-wording

Not a capability-claim edit. Reader-surface scan is the check that ran (`check_reader_surface.py` source and rendered). No README or family-status row was changed.

## Remaining risks

- Shinichi's sign-off on the #1244 convergence/estimand veto is still required before merge. This repair does not change that gate.
- Full shards 2/8 and 3/8, `Pkg.test()`, JET, and Aqua were not re-run locally. The CI failures in those shards were the missing-file include and the assignment assertion, both removed.
- Issue 1146 (refuse `K = 0`) is not done here. The stray include and the false check-log line are gone so this PR no longer claims that test.

## Rose verdict

Rose verdict: PASS WITH NOTES — Documenter and the two shard root causes are repaired and locally checked; full shards, JET, and Aqua were not re-run, and the quadratic veto still needs Shinichi's sign-off.
