# After-task: parity miss_VP_gr (2026-12-06)

## Goal

Scorecard row `miss_VP_gr`: export Julia twins of gllvmTMB `VP`, `phylo_rr`, `gr`, and `spde` with deprecation behaviour aligned to R's `scan_for_deprecated` map.

## Evidence

- `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 julia --project=. --startup-file=no test/auto/test_parity_miss_VP_gr.jl` → **12 pass, 0 fail, 1 broken** (R `parity_miss_VP_gr.toml` not generated on VM during this run; generator script committed).

## Rose

Julia-only experimental exports + alias-fit equality tests. Not full multivariate `VP()` parity on `GllvmFit`; R numeric pins pending maintainer/Totoro run of `generate_parity_miss_VP_gr.R`.

## Files

- `src/deprecated_aliases.jl`, `src/GLLVModels.jl`
- `test/auto/test_parity_miss_VP_gr.jl`, `test/fixtures/parity_miss_VP_gr/*`
- `docs/src/api.md`, `docs/dev-log/check-log.md`