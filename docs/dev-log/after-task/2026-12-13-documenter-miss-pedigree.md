# After Task: Documenter missing docs for miss_pedigree

## Goal

Make the existing `miss_pedigree` branch pass Documenter and the reader-surface checks without weakening Documenter strictness.

## Implemented

Documenter stopped on `:missing_docs` for `pedigree_to_A`, `pedigree_to_Ainv_sparse`, and `_pedigree_column_vectors`. The two exported constructors are now in the public API `@docs` block. The unexported column helper is listed on the low-level reference page, the same place other internal docstrings are recorded. The animal-model guide now points at the constructors and still sends `relatedness_cov` a precomputed matrix. `docs/make.jl` `warnonly` remains `false`. `.github/` was not edited.

## Mathematical Contract

No likelihood or parameterisation change. Henderson dense **A** and Henderson/Quaas sparse **A⁻¹** stay as already pinned against the gllvmTMB oracle in `test/test_parity_miss_pedigree.jl`.

## Files Changed

- `docs/src/api.md` — public `@docs` entries for `pedigree_to_A` and `pedigree_to_Ainv_sparse`.
- `docs/src/low-level-reference.md` — `@docs` entry for `_pedigree_column_vectors`.
- `docs/src/structured-dependence.md` — animal-model prose points at the experimental constructors.
- `docs/dev-log/check-log.md` — this check.
- `docs/dev-log/after-task/2026-12-13-documenter-miss-pedigree.md` — this report.

## Tests Added

None. The failure was missing manual entries for docstrings that already exist. No new likelihood behaviour.

## Benchmark Numbers

Benchmarks: N/A — no hot-path change. Documentation pages only.

## R-Parity Verdict

Parity: N/A — change does not touch the parity surface. The existing oracle pin is unchanged.

## JET / Allocs / Aqua Verdicts

- JET: not run — no `src/` change.
- Allocs: not run — no hot path.
- Aqua: not run — no `Project.toml`, export, or source change.

## Checks Run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GLLVM_DOCS_DEPLOY=false julia --project=docs docs/make.jl
# exit 0. CheckDocument passed. VitePress build complete in 10.48s.
python3 tools/check_reader_surface.py --landing-contract
# LANDING_CONTRACT_PASS
# READER_SURFACE_PASS source_files=23
python3 tools/check_reader_surface.py --rendered docs/build/1
# READER_SURFACE_PASS rendered_pages=37
```

## Consistency Audit

Searched the edited pages for the old animal-model wording:

```sh
rg "does NOT parse pedigrees|kinship2|pedigree_to_A" docs/src/api.md docs/src/structured-dependence.md docs/src/low-level-reference.md
```

`does NOT parse pedigrees` and `kinship2` are gone from those pages. `pedigree_to_A` is named on the API page, the low-level page, and the animal-model guide. `docs/src/gllvmtmb-parity.md` still describes the fitted animal model through `relatedness_cov` only; this change does not promote that row.

## GitHub Issue Maintenance

No issue action. PR #1663 stays open. Title and body were not edited. Nothing was merged.

## What Did Not Go Smoothly

The first local `Pkg.instantiate()` on `docs/` failed because `GLLVModels` is not a registry package. The Documenter workflow's `Pkg.develop(PackageSpec(path=pwd()))` then instantiate succeeded. Generated `docs/Manifest.toml` stays gitignored.

## Team Learning

New exported docstrings have to land in a canonical `@docs` block in the same change as the export; `checkdocs` with `warnonly = false` treats an omitted docstring as a failed build.

## Remaining Risks

- `docs/src/gllvmtmb-parity.md` does not yet name `pedigree_to_A` / `pedigree_to_Ainv_sparse`. They stay experimental and are not a capability-matrix promotion.
- Full `Pkg.test()` was not re-run. Julia CI shards on `4051302b0` were already green; this commit does not change `src/` or `test/`.

## Known Limitations

`relatedness_cov` still validates a matrix. It does not read a pedigree table. `pedigree_to_Ainv_sparse` still requires every parent to appear in the `id` column. Both constructors remain experimental.

## Next Command

none — Documenter and reader-surface checks for this docs repair are closed. CI on the pushed commit is the remaining confirmation.

## Rose Verdict

Rose verdict: PASS WITH NOTES — docs-only repair; the parity page still does not name the experimental pedigree constructors, and the full test suite was not re-run.
