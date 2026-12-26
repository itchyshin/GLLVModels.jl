# Truncated NB1 reader surface (refs #1664)

The rendered API page failed `tools/check_reader_surface.py --rendered` on Documenter run 47939792063 (`api.html` process-terminology). Cause: the public docstring of `fit_truncated_nbinom1_gllvm` contained the word `dev-log`. The limitation (no Laplace breakdown guard, no per-trait φ) stays in the docstring; the internal path does not. `warnonly = false` in `docs/make.jl` was not changed. `CERTIFIED_CELLS` was not touched.

Local checks, Julia 1.10.14, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`:

- `GLLVM_DOCS_DEPLOY=false julia --project=docs docs/make.jl` exit 0
- `python3 tools/check_reader_surface.py --landing-contract` exit 0 (`LANDING_CONTRACT_PASS`, `READER_SURFACE_PASS source_files=23`)
- `python3 tools/check_reader_surface.py --rendered docs/build/1` exit 0 (`READER_SURFACE_PASS rendered_pages=37`)

Full `Pkg.test()` was not run. The CI shard 8/8 `CERTIFIED_CELLS` failure stays under PENDING-DECISION Q-T2.
