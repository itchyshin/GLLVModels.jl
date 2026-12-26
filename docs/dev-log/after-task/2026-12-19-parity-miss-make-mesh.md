# After Task: Numeric twin tests for miss_make_mesh

## Goal

Add deterministic numeric parity tests for scorecard row `miss_make_mesh` (`make_mesh`, `get_crs`, `add_utm_columns`, `GllvmTMBMesh`) and fix any bounded Julia bug those tests surface.

## Implemented

`test/auto/test_parity_miss_make_mesh.jl` pins UTM EPSG inference across hemispheres, zone edges, and the antimeridian; pins WGS84 UTM easting/northing against the existing gllvmTMB oracle and against UTM false-easting / false-northing identities; and checks `GllvmTMBMesh` barycentric row sums, FEM symmetry / PSD-SPD structure, and end-to-end `fit_spde_gaussian` / `fit_spde_latent_gllvm` compatibility.

The tests surfaced a real lattice bug: `make_mesh(...; type = :cutoff_search)` started at `cutoff = span * 1e-6`, which on a unit square asked for about 1.44e12 nodes and threw `OutOfMemoryError`. The same unbounded lattice also OOM'd `type = :cutoff` at `cutoff = 1e-4`. The lattice builder now refuses meshes above 1,000,000 nodes, and `cutoff_search` walks candidate cutoffs from coarse to fine, skipping oversized lattices.

## Mathematical Contract

WGS84 UTM (EPSG 326zz north / 327zz south): zone `floor((lon + 180) / 6) + 1`, with longitude 180 mapped to zone 60; equator counted as northern (`lat >= 0`); false easting 500 km at the central meridian; southern false northing 10,000 km. `get_crs` returns the predominant zone and hemisphere, matching gllvmTMB `R/crs.R`. Mesh FEM follows the P1 SPDE construction in Lindgren, Rue, and Lindström (2011).

## Files Changed

- `src/spde_mesh_r_api.jl`: lattice node cap; coarse-to-fine `cutoff_search`.
- `test/auto/test_parity_miss_make_mesh.jl`: new twin tests.
- `docs/dev-log/after-task/2026-12-19-parity-miss-make-mesh.md`: this report.

## Tests Added

One new auto file, eight testsets, 353 assertions. They compare against the gllvmTMB oracle fixture, independent UTM identities, malformed-input paths, and neighbouring SPDE fitters.

## Benchmark Numbers

N/A — no hot-path change. The lattice cap only rejects previously unbounded allocations.

## R-Parity Verdict

Parity: within tolerance (scorecard comparator `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)` on the pinned CRS/UTM oracle). Julia's USGS series UTM northing differs from the stored `sf::st_transform` oracle by about 0.48 mm (4.8e-7 km), inside that comparator. Mesh vertex counts remain a documented lattice-vs-fmesher difference (Julia 36 vs R 35 on the scorecard fixture).

## JET / Allocs / Aqua Verdicts

- JET: not run — this slice did not change hot-path types beyond a node-count guard.
- Allocs: not run — no inner-loop allocation claim.
- Aqua: not run — no export or `Project.toml` change.
- `Test.detect_ambiguities(GLLVModels; recursive = false)`: 0 ambiguities.

## Checks Run

Julia 1.10.14, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`.

```
julia --project=. --startup-file=no -e 'include("test/auto/test_parity_miss_make_mesh.jl"); include("test/test_spde_mesh.jl"); include("test/test_spde_orphan_mesh_node.jl"); include("test/test_spde_delaunay.jl"); include("test/test_spde_delaunay_scale.jl"); include("test/test_spde_projector_validation.jl"); include("test/parity/test_scorecard_miss_make_mesh.jl")'
```

- `test/auto/test_parity_miss_make_mesh.jl`: 353 passed, 0 failed, 0 errored
- `test/test_spde_mesh.jl`: 16 passed, 0 failed, 0 errored
- `test/test_spde_orphan_mesh_node.jl`: 5 passed, 0 failed, 0 errored
- `test/test_spde_delaunay.jl`: 112 passed, 0 failed, 0 errored
- `test/test_spde_delaunay_scale.jl`: 19 passed, 0 failed, 0 errored
- `test/test_spde_projector_validation.jl`: 12 passed, 0 failed, 0 errored
- `test/parity/test_scorecard_miss_make_mesh.jl`: 20 passed, 0 failed, 0 errored, 1 broken (pre-existing lattice vs fmesher vertex-count `@test_broken`)

## Consistency Audit

`rg "cutoff_search|get_crs|add_utm_columns" README.md` returned no hits. Public names remain listed in `docs/src/api.md`. No README / capability-matrix rewrite in this slice.

## GitHub Issue Maintenance

Refs #1649. No issue comment, no status change, no merge.

## What Did Not Go Smoothly

`cutoff_search` was unusable on ordinary unit-square coordinates because the first candidate lattice was unbounded. That is now a skipped candidate rather than an OOM.

## Team Learning

A lattice mesher cannot reuse fmesher's `span * 1e-6` cutoff floor without a node-count guard.

## Remaining Risks

- Julia UTM uses the USGS series, so millimetre-level differences versus `sf`/PROJ remain.
- Mesh geometry and vertex counts still differ from fmesher by construction.
- `id_col` remains unsupported in the Julia `make_mesh` port.

## Known Limitations

Lattice meshes, ignored `convex`/`concave` boundaries, and no `id_col`. `ll_crs` other than EPSG:4326 is refused.

## Next Command

`julia --project=. --startup-file=no -e 'include("test/auto/test_parity_miss_make_mesh.jl")'`

## Rose Verdict

Rose verdict: PASS WITH NOTES — CRS/UTM twins and mesh contracts pass; lattice-vs-fmesher vertex counts and millimetre UTM series differences remain documented residuals.
