# After Task: Merge ordinal log-scale tail onto current main

## Goal

Bring draft PR #1719 (`cursor/ordinal-logscale-tail-000c`) forward onto current `origin/main` without rewriting history, and keep the shared-cutpoint mode search on the same log-scale kernel as the likelihood.

## Implemented

`origin/main` still floored ordinal category probabilities at `1e-12`, so the PR was not superseded. The older commit message passed `tools/wrong_close_guard.py`. A forward merge of `origin/main` conflicted only in `docs/dev-log/check-log.md`, which was left matching `origin/main`. After the merge, `_ordinal_site_logpost` and `_ordinal_site_floored` still used the old `1e-12` floor that main had added for the damped shared-cutpoint search; those two helpers now call `_ord_logprob` and the `log(1e-300)` floor. The f8-10 damped-mode oracle uses the same kernel.

## Files Changed

- `src/families/ordinal.jl` — shared-cutpoint site log-posterior and floor test use `_ord_logprob`.
- `test/auto/test_ordinal_shared_mode_damped_f810.jl` — oracle matches the log-scale kernel.
- `docs/dev-log/after-task/2026-12-26-ordinal-logscale-tail-merge.md` — this report.
- `docs/dev-log/check-log.md` — unchanged from `origin/main`.

## Tests Added

No new test file. The existing `test/auto/test_ordinal_logscale_tail.jl` still covers the tail witness. The f8-10 oracle change keeps that file comparing the mode search to the objective the search now uses.

## Benchmark Numbers

N/A — no timed hot-path benchmark.

## R-Parity Verdict

Parity: N/A for a live R run. The kernel is the gllvmTMB log-scale formulas already on this branch. `GLLVM_PARITY_TESTS` was unset; the live paired cell stayed broken/skipped.

## JET / Allocs / Aqua Verdicts

- JET: not run.
- Allocs: not run.
- Aqua: not run.

## Checks Run

Julia 1.10.14, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1`. Targeted ordinal files only (no full `Pkg.test()`):

- 34 ordinal / AGHQ / phylo-ordinal / convergence-sweep files
- **2575 passed, 0 failed, 1 broken**, total 2576
- The broken cell is the skipped live R paired test in `test/test_second_order_ordinal_pertrait_ci.jl`
- `test/auto/test_ordinal_logscale_tail.jl`: 64 passed
- `test/auto/test_ordinal_shared_mode_damped_f810.jl`: 1397 passed

## Consistency Audit

`docs/dev-log/check-log.md` matches `origin/main`. `.github/` and `AGENTS.md` were not edited beyond the merge bringing in `origin/main`. PR remains draft.

## GitHub Issue Maintenance

No issue action. Draft PR #1719 stays open.

## What Did Not Go Smoothly

Git auto-merged `src/families/ordinal.jl` without a conflict marker, but main's later shared-cutpoint log-posterior still used `log(max(P, 1e-12))`. That had to be wired to `_ord_logprob` after the merge.

## Team Learning

After a long-lived ordinal PR, inspect auto-merged likelihood helpers for later floor sites, not only the conflicted files.

## Remaining Risks

- Full `Pkg.test()`, JET, and Aqua were not run.
- The live gllvmTMB ordinal parity cell was not run.
- `_clamp_eta` at `±30` is unchanged.

## Known Limitations

Predict, simulate, and probability-scale `_ord_prob` stay on the CDF. This merge does not change a public signature.

## Next Command

`OPENBLAS_NUM_THREADS=1 julia --project=. -e 'using Pkg; Pkg.test()'` when a full-suite slot is available.

## Rose Verdict

Rose verdict: PASS WITH NOTES — targeted ordinal tests are green after the forward merge, but the full suite, JET, Aqua, and the live R cell were not run.
