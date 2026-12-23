# After-task: profile_cross_rho reference and convergence field (2026-12-15)

Decisions G9 (Q-F5-1) and lane-level (Q-F5-3), Shinichi 15 Dec.

- Q-F5-1: `relative_logLik` and `delta_deviance` use the best eligible refit as reference; NaN on other rows (gllvmTMB `kernel-helpers.R:238-268`). Docstring updated.
- Q-F5-3: only `:converged` is read.
- Tests: `test/test_postfit_tables.jl` 1.6 testset, new assertions only. No existing assertion moved (the pinned lines compare against `maximum(logLik)` on an all-eligible stub, where the values are identical).
- Not covered: the Julia version still throws when no refit is eligible; R warns and falls back to the unhealthy fits.
