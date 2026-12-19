# After-task: Documenter repair for miss_VP_gr (2026-12-13)

## Goal

Make the ready PR #1673 documentation build pass Documenter's strict checks and the reader-surface audit.

## Claim

The six docstrings that Documenter rejected are now included in the API reference `@docs` block, and the `PhyloLatentKeyword` cross-reference from `fit_phylo_latent_keyword` has a manual anchor. `docs/make.jl` still has `warnonly = false`.

## Cause

CI Documenter job `147059947333` (run `47936836044`, head `c77ff9057`) stopped before rendering:

- `Cannot resolve @ref` for `` [`PhyloLatentKeyword`](@ref) `` in `docs/src/api.md` (the expanded docstring of exported `fit_phylo_latent_keyword`).
- Missing docs: `PhyloLatentKeyword`, `GrKeyword`, `gr(::Symbol)`, `spde(::Any, ::Any)`, `VP(::TwoLevelFit)`, `SpatialIndepKeyword`.

`PhyloLatentKeyword` and `GrKeyword` are exported. `gr`, `spde`, `VP`, and `SpatialIndepKeyword` are unexported and are listed with the `GLLVModels.` qualifier. No likelihood, export list, or test tolerance changed.

## Evidence

Julia 1.13.5, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `GLLVM_DOCS_DEPLOY=false`:

- `julia --project=docs docs/make.jl` → exit 0 (VitePress build complete).
- `python3 tools/check_reader_surface.py --landing-contract` → `LANDING_CONTRACT_PASS`, `READER_SURFACE_PASS source_files=23`.
- `python3 tools/check_reader_surface.py --rendered docs/build/1` → `READER_SURFACE_PASS rendered_pages=37`.

Rendered `docs/build/1/api.html` contains the `PhyloLatentKeyword`, `GrKeyword`, `gr`, `spde`, `VP(::TwoLevelFit)`, and `SpatialIndepKeyword` entries. Package tests were not re-run: `src/` is unchanged, and the Julia shards on this head were already green.

## Files

- `docs/src/api.md`
- `docs/dev-log/check-log.md`
- `AGENTS.md` (phase snapshot only)

## Rose verdict

PASS WITH NOTES — documentation index only. Documenter strictness is unchanged. This does not move the `miss_VP_gr` scorecard row or claim R parity beyond the pins already on the branch.
