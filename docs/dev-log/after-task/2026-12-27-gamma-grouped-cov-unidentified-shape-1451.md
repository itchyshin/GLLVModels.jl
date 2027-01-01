# After Task: Gamma grouped covariate unidentified large shape (refs #1451)

## 1. Goal

Stop `fit_gamma_gllvm_grouped_cov` from reporting `converged = true` on the
seed-46 Gamma + X cell after two shapes run to an interpolation ridge
(`α` near `1e8` to `1e14`) and the Laplace log-likelihood sits a few
hundredths above the identified basin.

## 2. Implemented

After the grouped covariate fit, each group with `α > 1e5` is checked for
log-shape curvature of the Laplace negative log-likelihood. If that curvature
is below `1e-2` (or non-finite), the shape is treated as unidentified: the
fit keeps the maximised log-likelihood and reports `converged = false`, with
a warning. A large shape that the data still identify, as on
`gamma_huge_cov`, stays converged. The existing `α > 1e5` warning remains
informational and still does not change `converged` by itself.

The earlier restart that kept a lower log-likelihood and reported
`converged = true` was rejected in review. This change keeps the higher
ridge value and reports not converged.

## 3. Files Changed

- `src/families/grouped_dispersion.jl`
- `test/auto/test_issue_1451_gamma_grouped_cov.jl`
- `news/gamma-grouped-cov-unidentified-shape-1451.md`
- `docs/dev-log/after-task/2026-12-27-gamma-grouped-cov-unidentified-shape-1451.md`

## 4. Checks Run

`OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1`, Julia 1.13.5.

Live issue-cell values after the change: `converged = false`,
`loglik = -160.7239999926933`,
`α = [2.542, 2.725, 3.128, 9.966e13, 1.481e8]`. `gamma_huge_cov` stays
`converged = true` with `α ≈ 1.353e8`.

- `test/auto/test_issue_1451_gamma_grouped_cov.jl`: 28 passed, 0 failed
- `test/test_gamma_shape_upper_warn.jl`: 50 passed, 0 failed
- `test/test_gamma_beta_upper_boundary.jl`: 97 passed, 0 failed
- `test/test_gamma_grouped_mode_search.jl`: 18 passed, 0 failed
- `test/test_gamma_cov_dispersion_routes_1450.jl`: 14 passed, 0 failed
- `test/test_gamma_x_identity.jl`: 7 passed, 0 failed
- `test/test_gamma_grouped_ci_y_floor.jl`: 7 passed, 0 failed
- `test/test_cov_mode_search_gamma.jl`: 41 passed, 0 failed
- `test/test_grouped_dispersion_beta_gamma.jl`: 24 passed, 0 failed
- `test/auto/test_grouped_hessian_symbol.jl`: 21 passed, 0 failed
- `test/auto/test_test_file_assignment.jl`: 2739 + 45 passed, 0 failed
- `test/auto/test_news_fragments.jl`: 2701 passed, 0 failed

Full `Pkg.test()`, JET, Allocs, and Aqua were not run. This PR leaves #1451 open.

## 5. Rose Verdict

Rose verdict: PASS WITH NOTES — targeted Gamma tests passed; full suite, JET,
and Aqua were not run; the issue-cell log-likelihood remains the ridge value
and is not claimed to match gllvmTMB.
