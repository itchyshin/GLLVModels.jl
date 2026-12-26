# After Task: derive make_phy tip ids from the edge list

## Goal

Stop `make_phy` from treating nodes `1:n_leaves` as the tips when an internal
node is numbered below a real tip (CCE-18 G05 phylo-F2).

## Implemented

`make_phy` now sets `leaf_indices` to the nodes that never appear as a parent,
sorted by ascending node id. That is exactly `1:n_leaves` when the edge list
is already leaves-first. The derived count must equal `n_leaves`, and
`leaf_names` must have that same length, in the same order. Default names are
`L` plus the tip's node id, so a leaves-first tree is still `L1` … `Lp`.
`sigma_phy_dense` already indexes `phy.leaf_indices`; the leaf block follows
the derived tips. The precision matrix stays in the caller's node ids.
`augmented_phy` still renumbers Newick tips to `1:p`.

## Mathematical Contract

On a phylogenetic tree the Brownian covariance at unit phylogenetic variance
is the length of the shared path from the root to the most recent common
ancestor of the two tips (Hadfield & Nakagawa 2010, augmented-state precision;
the leaf block is `S Q_cond⁻¹ S'`). For the ultrametric edges `5→2`, `2→1`,
`2→3` of length `0.5` and `5→4` of length `1`, the tips are nodes `1`, `3`,
and `4`. In that order the covariance is `1` on the diagonal, `0.5` between
tips `1` and `3`, and `0` between tip `4` and either of the other tips.

## Files Changed

- `src/sparse_phy.jl`: tip derivation, name alignment, docstring
- `test/test_sparse_phy.jl`: regression for the ultrametric edge list
- `docs/dev-log/check-log.md`: this run's tallies
- `docs/dev-log/after-task/2026-12-12-make-phy-tip-ids.md`: this report
- `AGENTS.md`: phase-snapshot bullet (left out when this landed with batch L)

## Tests Added

One testset, `make_phy tip ids follow childless nodes`, plus a leaves-first
`leaf_indices == [1, 2, 3]` assertion on the existing Newick-matched edge list.

Tests of the tests:

- The new testset failed on the unfixed constructor: `leaf_indices` was
  `[1, 2, 3]`, and `sigma_phy_dense` entry `(1, 3)` evaluated to `0.5`
  rather than `0.0`. File tally before the fix: 52 passed, 9 failed, 2
  errored, 1 broken.
- Independent calculation: the same topology numbered leaves-first
  (`5→4`, `4→1`, `4→2` length `0.5`, `5→3` length `1`) has tips `1:3` and
  the same covariance matrix.
- Failure path: `leaf_names` of the wrong length throws, and a 5-node star
  with four childless nodes throws because the tip count is not `n_leaves`.

## Benchmark Numbers

N/A. no hot-path change. Tip ids are one pass over the edge list at
construction. `sigma_phy_dense` still extracts `phy.leaf_indices` and is only
used on small trees in tests.

## R-Parity Verdict

Parity: N/A. the Newick constructor and the Gaussian marginal are unchanged.
No gllvmTMB cell was re-run. The defect is the edge-list constructor selecting
an internal node as a tip, which made the Julia leaf covariance wrong for that
numbering.

## JET / Allocs / Aqua Verdicts

- JET: not run (phylo suite only; full `Pkg.test()` not run)
- Allocs: not run (no inner-loop change)
- Aqua: not run (no export or `Project.toml` change)

## Checks Run

Julia 1.10.14. `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`,
`JULIA_NUM_THREADS=1`.

Unfixed constructor, `julia --project=. --startup-file=no test/test_sparse_phy.jl`:

`52 passed, 9 failed, 2 errored, 1 broken`.

Wired phylo / `sparse_phy` files (the `_shard_include` list, including
`test_sparse_phy_grad.jl`) on the unfixed constructor. Files that `using`
ForwardDiff or Optim were re-run with `--project=.` after a temp environment
without those direct dependencies reported `Package … not found`. Comparable
tally:

`1435 passed, 9 failed, 2 errored, 9 broken` (1455 total).

The 9 failures and 2 errors are only `make_phy tip ids follow childless nodes`.

Same files after the fix:

`1446 passed, 0 failed, 0 errored, 9 broken`.

`test/test_sparse_phy.jl` after the fix:

`63 passed, 0 failed, 0 errored, 1 broken`.

The 9 broken results are pre-existing `@test_skip` / `@test_broken` rows
(signed-σ recovery, the sparse-Cholesky slope skip, latent-paired receipt
skips and `@test_broken`, the gamma-family boundary skip, the contrast slope
skip, and one receipt `@test_skip`).

## Consistency Audit

```text
rg "make_phy|leaves-first" README.md docs/src CLAUDE.md src/sparse_phy.jl
```

`docs/src/tutorial.md` still calls `AugmentedPhy` from `augmented_phy` /
`make_phy` a leaves-first representation. That remains true for
`augmented_phy` and for a leaves-first `make_phy`. It is not true of the
`Q` row order when `make_phy` is given another numbering. `PrecisionPhy`
still permutes as if rows `1:p` of the root-dropped precision are the tips
(`src/phylo_precision.jl`). README and CLAUDE.md do not mention this
constructor bug. No README or CHANGELOG claim was edited.

## GitHub Issue Maintenance

Issue search `repo:itchyshin/GLLVModels.jl make_phy tip OR leaf_indices phylo`
returned no issues. No issue was opened or commented on.

## What Did Not Go Smoothly

A first pass of the phylo files under `--project=.` skipped or errored the
files that `using` StableRNGs, JSON3, or Distributions directly, because those
are test-environment dependencies. A temp environment that develops this
package and adds those three packages ran them. A later unfixed run in that
temp environment could not `using` ForwardDiff or Optim (they are direct
dependencies of the package project, not of the temp environment). Those
seven files were re-run on the unfixed source with `--project=.` and matched
the post-fix counts (266 passed, 1 broken).

## Team Learning

Constructor contracts that say a numbering convention is optional have to
derive the convention from the graph, or the tests never leave the
recommended numbering.

## Remaining Risks

Update, 2026-12-22 (refs #1724): the first bullet below, and the notes on `PrecisionPhy`
above, describe the first version of this change. `PrecisionPhy(phy::AugmentedPhy)` now
takes its tips from `phy.leaf_indices`, so it gives the same log-likelihood as the tree for
any `make_phy` numbering. The test is in `test/test_phylo_precision.jl`.

- `PrecisionPhy(phy::AugmentedPhy)` still assumes a leaves-first augmented
  state. A non-leaves-first `make_phy` tree is correct for `leaf_indices`,
  `leaf_names`, and `sigma_phy_dense`, and wrong if passed to `PrecisionPhy`.
- `docs/src/tutorial.md` still describes that native representation as
  leaves-first without this distinction.
- JET, Aqua, Allocs, and the full `Pkg.test()` suite were not run.

## Known Limitations

`make_phy` does not renumber nodes. Callers that need the leaves-first layout
`PrecisionPhy` permutes should pass a leaves-first edge list or use
`augmented_phy`. The new checks reject an edge list whose childless-node count
is not `n_leaves`, including a star on a `2*n_leaves-1` id span.

## Next Command

`julia --project=. --startup-file=no test/test_sparse_phy.jl`

## Rose Verdict

Rose verdict: PASS WITH NOTES. tip ids and the leaf covariance match the
ultrametric edge list, leaves-first callers are unchanged, and `PrecisionPhy`
plus the tutorial still assume a leaves-first augmented state.
