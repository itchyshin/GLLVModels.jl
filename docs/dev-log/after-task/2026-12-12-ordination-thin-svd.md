# Ordination SVD workspace

## 1. Goal

Avoid the square matrix of unused left singular vectors for tall ordination scores. The base was #1714 at `15398ab72bc3814ab0c829bb2c6e242fa7fce970`.

## 2. Implemented

Use the thin singular value decomposition when the number of sites is at least the number of latent axes. Keep all right singular vectors in the short-site case.

## 3a. Decisions and Rejected Alternatives

The allocator regression warms the entry point before measuring bytes. The relatively large ceiling tolerates routine workspace variation and still catches the 32 MB matrix on this fixture.

## 4. Files Touched

- `src/ordination.jl`
- `test/auto/test_ordination_svd_allocation.jl`
- `docs/dev-log/check-log.md`
- `AGENTS.md` phase snapshot
- `docs/dev-log/after-task/2026-12-12-ordination-thin-svd.md`

## 5. Checks Run

Julia 1.12.6 and bounds checks enabled.

```sh
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1 julia +1.12 --check-bounds=yes --project=. test/auto/test_ordination_svd_allocation.jl
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1 julia +1.12 --check-bounds=yes --project=. -e 'include("test/auto/test_ordination_svd_allocation.jl"); include("test/auto/test_ordination_few_sites.jl"); include("test/test_ordination.jl")'
```

The before run passed 3 checks and failed the allocation check, allocating 32,687,776 bytes. The after run passed 7 new checks, 28 short-site checks and 35 ordination and ordiplot checks. Warm allocation on the same input was 200,080 bytes.

## 6. Tests of the Tests

The test measures a 2,000-site, three-axis score matrix through `ordination`. It checks the tall rotation and coordinates against the full SVD. The existing short-site test checks the preserved axes.

## 7a. Issue Ledger

Stacked on the existing #1714 open draft. The overlapping #1491 docstring change addresses wording.

## 8. Consistency Audit

Both decompositions provide all right singular vectors in their respective shapes. Rotating site and species coordinates together preserves their product. Rose checked this identity and the before and after logs.

## 9. What Did Not Go Smoothly

The first invocation lacked the manifest and failed while loading Optim. The projects matched byte for byte, so tests used an ignored copy of the manifest from the same lane.

## 10. Known Residuals

Full package, quality-tool and documentation checks remain pending. The existing R twin receipt compares squared site radii. It does not measure SVD workspace.

## 11. Team Learning

Warm the entry point before measuring its allocation and test both score-matrix shapes. Memory receipt: exact-branch ownership and the source-path check informed the audit. Golden Set: the before and after logs show the allocation check caught the reported failure.

## 12. Cross-Product Coverage

The checks cover tall and short Julia ordination scores and the affected plotting-data path.
<!-- does NOT cover: full-package checks, timing, or a live R refit. -->

Rose verdict: PASS WITH NOTES. Focused source and test evidence supports a draft. Full integration remains open.
