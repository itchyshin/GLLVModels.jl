# After Task: Cutoff-search mesh allocation

## Goal
Avoid constructing every candidate lattice during cutoff search.

## Implemented
Calculate candidate dimensions using the existing grid-selection rule, choose by the same count distance and first-tie rule, then construct only that grid.

## Mathematical Contract
The candidate vertex count is nx × ny. Search order, target distance, grid dimensions and pad remain unchanged; the selected grid uses the same constructor as before.

## Files Changed
- src/spde_mesh_r_api.jl: separate dimension selection from allocation.
- test/auto/test_mesh_grid_allocation.jl: safe allocation-boundary and geometry comparisons.
- docs/dev-log/check-log.md and AGENTS.md: receipt and phase snapshot.

## Tests Added
Two testsets, eight assertions. A grid-constructor intercept safely made the pre-fix test fail; a safe subset of the old enumeration verifies the selected nodes and triangles. Excluded candidates have a provable lower bound over 1000 vertices and cannot beat the selected target distance.

## Benchmark Numbers
No timing benchmark. On the unit-square test with target 25, the old first candidate requested 1,439,990,400,016 vertices; interception prevented allocation. The selected candidate requests 25.

## R-Parity Verdict
The R twin uses fmesher; its geometry differs from this lattice. The existing cutoff scorecard, not a cutoff-search geometry comparator, ran as recorded below. This change makes no new R parity claim.

## JET / Allocs / Aqua Verdicts
- JET: not run.
- Allocs: no Allocs.jl run; candidate counts captured at the allocation boundary.
- Aqua: not run.

## Checks Run
On input head 9eda42da3a9a718ea1394383d304b6c0602c973d, Julia 1.12.6 with bounds checks and JULIA_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, JULIA_NUM_PRECOMPILE_TASKS=1: pre-fix count-only test 1 pass, 1 fail, exit 1; after the change count-only 2/2, geometry comparison 6/6, complete scorecard file 20 passed and one pre-existing broken, exit 0. Logs are in the local lane directory. Full core, Pkg.test(), and docs build not run.

## Consistency Audit
The public lattice and fmesher distinction is unchanged. No public defaults, tolerances, or pinned expectations changed.

## GitHub Issue Maintenance
No issue or PR action taken; local stack on open PR #1672.

## What Did Not Go Smoothly
The old path cannot safely be run to completion on the failing case; the test intercepted its grid constructor before allocation.

## Team Learning
Score candidate sizes before constructing objects that may be discarded.

## Remaining Risks
- Full package checks and independent Rose review remain outstanding.
- This does not resolve separate k-means geometry and initialization findings.
- The single pre-existing broken scorecard comparison remains unresolved.

## Known Limitations
The check is local to the specified unit-square case and does not establish fmesher geometry parity.

## Next Command
Run core and full package checks on the final integration head.

## Rose Verdict
FAIL — full package checks and independent review remain outstanding; not closed for merge.
