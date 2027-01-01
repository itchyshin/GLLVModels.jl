# Cutoff-search mesh allocation

## 1. Goal

Avoid allocating every candidate lattice during cutoff search on #1672 at `9eda42da3a9a718ea1394383d304b6c0602c973d`.

## 2. Implemented

Compute each candidate's dimensions, choose by distance to the target count, and construct the selected lattice. The first candidate wins a tie.

## 3a. Decisions and Rejected Alternatives

The grid count is `nx * ny`, so candidate selection needs dimensions alone. The selected grid goes through the original constructor with the original pad.

## 4. Files Touched

- `src/spde_mesh_r_api.jl`
- `test/auto/test_mesh_grid_allocation.jl`
- `docs/dev-log/check-log.md`
- `AGENTS.md` phase snapshot
- `docs/dev-log/after-task/2026-12-12-mesh-cutoff-search.md`

## 5. Checks Run

Julia 1.12.6 with bounds checks enabled.

```sh
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1 julia +1.12 --check-bounds=yes --project=. test/auto/test_mesh_grid_allocation.jl
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1 julia +1.12 --check-bounds=yes --project=. -e 'include("test/auto/test_mesh_grid_allocation.jl"); include("test/parity/test_scorecard_miss_make_mesh.jl")'
```

The before run passed one check and failed one. It intercepted a request for 1,439,990,400,016 vertices. The after run passed all eight new checks, selecting 25 vertices. The full affected scorecard passed 20 checks and retained its pre-existing broken fmesher comparison, exit 0.

## 6. Tests of the Tests

A contained module executes the source and intercepts the grid constructor before allocation. The second test compares the real nodes, triangles and projector with a safe enumeration using the old selection rule.

## 7a. Issue Ledger

Stacked on #1672. The mesh domain for k-means, coincident starting centres, and one-location support have a separate maintainer decision note.

## 8. Consistency Audit

Rose compared grid sizing, pad, search order and tie behavior, then checked the source-bound logs. The R twin uses fmesher, so the local geometry comparison uses the previous Julia lattice rule.

## 9. What Did Not Go Smoothly

The original first candidate was too large to construct safely. The regression records its dimensions instead.

## 10. Known Residuals

Full package, quality-tool and documentation checks remain pending. The one broken fixture records a difference between fmesher and the Julia lattice.

## 11. Team Learning

Score grid sizes before allocating grid coordinates. Memory receipt: exact-source checkout and the file-level overlap check established the scope. Golden Set: the before and after logs show that the allocation regression caught the defect.

## 12. Cross-Product Coverage

The checks cover the Julia cutoff search on the specified fixture and the existing mesh scorecard.
<!-- does NOT cover: fmesher geometry agreement, other mesh designs, or timing. -->

Rose verdict: PASS WITH NOTES. The focused evidence supports a draft. Full integration remains open.
