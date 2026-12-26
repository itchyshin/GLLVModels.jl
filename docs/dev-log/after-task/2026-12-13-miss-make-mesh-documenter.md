# After Task: Include miss_make_mesh docstrings in the manual

## 1. Goal

Make the Documenter build for PR #1672 pass by putting the four new public docstrings into a canonical `@docs` block, without relaxing `warnonly`.

## 2. Implemented

Documenter run `47935197678` stopped at `CheckDocument` with `:missing_docs` for `GLLVModels.GllvmTMBMesh`, `GLLVModels.make_mesh`, `GLLVModels.get_crs`, and `GLLVModels.add_utm_columns`. Those bindings already had docstrings in `src/spde_mesh_r_api.jl` and were exported, but no manual page listed them. They are now in the Spatial & SPDE `@docs` block in `docs/src/api.md`, next to `spde_mesh_grid` and `spde_mesh_delaunay`. `docs/make.jl` still has `warnonly = false`.

## 3a. Decisions and Rejected Alternatives

Include the existing docstrings in the API reference. Do not set `checkdocs` to `:none` or `warnonly` to `true`, and do not edit `.github/`.

## 4. Files Touched

- `docs/src/api.md`: four names in the Spatial & SPDE `@docs` block.
- `docs/dev-log/check-log.md`: local verification record.
- This after-task report.

### Test Scope

No package source or tests changed. The failing surface is the documentation build and the reader-surface checker.

## 5. Checks Run

- Julia 1.10.14, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `GLLVM_DOCS_DEPLOY=false`.
- `julia --project=docs docs/make.jl`: exit 0. Rendered `docs/build/1/api.html` contains `GllvmTMBMesh`, `make_mesh`, `get_crs`, and `add_utm_columns`.
- `python3 tools/check_reader_surface.py --landing-contract`: `LANDING_CONTRACT_PASS`, `READER_SURFACE_PASS source_files=23`.
- `python3 tools/check_reader_surface.py --rendered docs/build/1`: `READER_SURFACE_PASS rendered_pages=37`.
- Local `@warn` lines that did not fail the build: Vite chunk-size notice, Documenter skipping deployment outside CI, and DocumenterVitepress substituting a default `package.json`. Those messages are outside the `:missing_docs` failure.

## 6. Tests of the Tests

No new package test. The documentation build is the check that failed before the `@docs` entries and exits 0 after them.

## 7a. Issue Ledger

Refs #1649. No issue comment, no status change, no merge.

## 8. Consistency Audit

The public names and docstrings are unchanged. The manual now lists the same four exports Documenter already required. No capability or parity claim was rewritten.

## GitHub Issue Maintenance

No issue action. The existing PR #1672 stays open; title and body were not edited.

## 9. What Did Not Go Smoothly

The first Documenter attempt on this branch failed before HTML was rendered, so the rendered reader-surface step never ran in CI. It was run locally after the build succeeded.

## 11. Team Learning

A new exported docstring has to be named in some `@docs` block in the same change. `warnonly = false` turns that omission into a failed documentation build.

## 12. Cross-Product Coverage

Julia documentation only. The R mesh helpers were not changed.

### Known Residuals

- GitHub Actions still has to rerun the Documenter workflow on this commit.
- Full `Pkg.test()` was not rerun. This change does not touch `src/` or `test/`.
- Mesh vertex-count differences versus `fmesher` remain the partial row already recorded on the PR.

### Rose Verdict

PASS WITH NOTES — documentation index only; Documenter and both reader-surface checks pass locally, and the GitHub Documenter rerun is still outstanding.
