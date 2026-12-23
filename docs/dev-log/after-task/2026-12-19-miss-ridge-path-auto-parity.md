# After Task: miss_ridge_path auto numeric twin (refs #1649)

## Goal

Add a comprehensive deterministic numeric twin for scorecard row `miss_ridge_path` and fix any bounded `ridge_path` parity bug against `gllvmTMB::ridge_path`.

## Implemented

`test/auto/test_parity_miss_ridge_path_twin.jl` pins the gllvmTMB oracle, return structure, tau-grid sorting, shrinkage as the ridge scale grows, the J1 MAP objective, unpenalised `logLik_at_map`, reproducibility, and invalid-input handling.

`_validate_ridge_tau` now rejects `-Inf`. The previous `t > 0 || isinf(t)` check admitted `-Inf`, which then took the plain-ML branch. gllvmTMB rejects `any(tau <= 0)`.

## Files Changed

- `src/ridge_path.jl` — reject `-Inf` in the tau grid.
- `test/auto/test_parity_miss_ridge_path_twin.jl` — auto-discovered numeric twin.

## Tests Added

210 assertions in the new auto file. They compare to the stored gllvmTMB oracle, an independent MAP objective, and malformed inputs.

## Checks Run

Julia 1.10.14, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`:

- `test/auto/test_parity_miss_ridge_path_twin.jl`: 210 passed, 0 failed
- `test/test_parity_miss_ridge_path.jl`: 125 passed, 0 failed
- `test/auto/test_gaussian_ridge_refused_f808.jl`: 15 passed, 0 failed
- `test/test_binomial_ridge.jl`: 32 passed, 0 failed
- `test/test_nb1_poisson_ridge.jl`: 552 passed, 0 failed
- `test/test_nb_grouped_poisson_ridge.jl`: 31 passed, 0 failed
- `test/test_nb_cov_ridge_polish_grad.jl`: 8 passed, 0 failed

Oracle max `|Δ|`: max_loading 3.35e-6, communality 0, logLik_at_map 2.17e-6.

`Test.detect_ambiguities(GLLVModels)`: 0.

## Rose Verdict

Rose verdict: PASS WITH NOTES — Gaussian J1 `ridge_path` twin only; non-Gaussian families and the R print classifier are outside this slice. `docs/dev-log/check-log.md` was not edited (standing constraint).
