# After Task: Ordination SVD workspace

## Goal
Avoid allocating an unused square matrix of left singular vectors for tall site-score matrices while retaining all latent axes for fewer sites than axes.

## Implemented
The principal rotation uses a thin SVD when n ≥ K and a full SVD when n < K. No public defaults or output dimensions change.

## Mathematical Contract
For orthogonal R, (S R)(L R)' = S L'. Both SVD modes supply K right singular vectors in their respective shape regimes.

## Files Changed
- src/ordination.jl: select SVD shape.
- test/auto/test_ordination_svd_allocation.jl: allocation and rotation regression.
- docs/dev-log/check-log.md and AGENTS.md: receipt and phase snapshot.

## Tests Added
One testset, seven assertions; the allocation assertion failed before the change. It compares tall full-SVD and selected rotations and coordinates. Existing short-site and ordination files were run in full.

## Benchmark Numbers
On this Mac, warm Julia allocation was 32,687,776 bytes before and 200,080 after for n=2000, K=3. This is an allocation regression check, not a timing benchmark.

## R-Parity Verdict
No new parity claim. The existing P1 extract_ordination receipt compares rotation-invariant per-site squared radii and does not test this SVD workspace. The R extractor is a distinct interface.

## JET / Allocs / Aqua Verdicts
- JET: not run.
- Allocs: measured bytes above; Allocs.jl not run.
- Aqua: not run.

## Checks Run
On input head 15398ab72bc3814ab0c829bb2c6e242fa7fce970, with JULIA_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, JULIA_NUM_PRECOMPILE_TASKS=1, Julia 1.12.6 and bounds checking: pre-fix new file 3 passed, 1 failed (expected), exit 1; after fix new file 7/7, short-site file 28/28, full test_ordination.jl 35/35, exit 0. Logs are in the local lane directory. The full package suite and docs build were not run.

## Consistency Audit
The existing ordination documentation describes orthogonal rotation and remains applicable. The P1 receipt compares radii rather than rotation matrices. No API or tolerance changed.

## GitHub Issue Maintenance
No issue, comment, or PR action was taken; this is a local stack on open PR #1714.

## What Did Not Go Smoothly
The first attempted run lacked a manifest and failed loading Optim. Identical Project.toml hashes permitted copying the same-lane manifest; the subsequent red and green runs used it. The host was heavily loaded.

## Team Learning
Check SVD output dimensions as well as returned results when allocating full decompositions.

## Remaining Risks
- Full core suite, Pkg.test(), JET, Aqua, and independent Rose review remain outstanding.
- This result is limited to Julia 1.12.6 and the stated fixture; it is not R parity evidence.

## Known Limitations
No performance timing or broader platform guarantee was measured.

## Next Command
Run the package core and full checks on the final integration head.

## Rose Verdict
FAIL — full package checks and independent Rose review remain outstanding; task not closed for merge.
