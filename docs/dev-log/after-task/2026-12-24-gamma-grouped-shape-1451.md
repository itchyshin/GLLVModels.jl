# After Task: Gamma grouped covariate shape restart (refs #1451)

## Goal

Stop `fit_gamma_gllvm_grouped_cov` from reporting `converged = true` on the
#1451 cell after two shapes run to an interpolation ridge (`α` near `1e8` to
`1e14`) and the Laplace log-likelihood sits a few hundredths above gllvmTMB.

## Implemented

After the first L-BFGS run, if any fitted shape is above `1e5`, the covariate
fitter resets those log-shapes to `log(5)` and reoptimises once from the current
minimizer. The restart is kept only when it converges, strictly fewer groups
remain above `1e5`, and the log-likelihood drop is at most 1. A genuine large
shape climbs back above `1e5`, so the original run is kept. Public API and
defaults are unchanged. `converged` is still not flipped merely because a shape
is above `1e5`.

Resetting to the warm-start value 2 returned to the ridge on the issue cell.
Resetting to 5 or 10 left it.

## Mathematical Contract

The Laplace marginal is unchanged. The restart only chooses between two
already-defined basins of that objective. The higher Laplace value on this cell
is the over-interpolated ridge; the accepted restart is the basin whose
log-likelihood matches gllvmTMB 0.9.1 on the stored responses.

## Files Changed

- `src/families/grouped_dispersion.jl`
- `test/auto/test_gamma_grouped_shape_1451.jl`
- `news/gamma-grouped-shape-1451.md`
- `docs/dev-log/after-task/2026-12-24-gamma-grouped-shape-1451.md`

## Tests Added

14 assertions in `test/auto/test_gamma_grouped_shape_1451.jl`. They compare the
fitted log-likelihood to the twin value on the stored issue cell and on seed
544, and they bound the remaining large shapes. Those assertions fail on the
pre-restart fit (`logLik` `-160.723999993`, shapes near `1e14` and `1e8`).

## Benchmark Numbers

N/A — no hot-path change. The extra L-BFGS run happens only when a shape is
already above `1e5`.

## R-Parity Verdict

Parity: within tolerance on the stored #1451 cell. After the restart, Julia
1.10.14 `logLik` is `-160.759823108` and Julia 1.13.4 is `-160.759823004`,
against gllvmTMB 0.9.1 `-160.759822852`. Seed 544 matches `-150.937562093`.
One shape on the issue cell remains above `1e5` on both engines (Julia about
`1.7e7` to `2.7e7`; R about `3.9e8`). The original issue gap of about 0.130
was against gllvmTMB 0.8.0 (`-160.853`).

## JET / Allocs / Aqua Verdicts

- JET: not run — optimiser restart, not a marginal rewrite
- Allocs: not run — same reason
- Aqua: not run — no export, dependency, or `Project.toml` change

## Checks Run

`OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1`, Julia 1.10.14 unless noted.

- `test/auto/test_gamma_grouped_shape_1451.jl`: 14 passed, 0 failed
- same file on Julia 1.13.4: 14 passed, 0 failed
- `test/auto/test_news_fragments.jl`: 1964 passed, 0 failed
- `test/test_gamma_shape_upper_warn.jl`: 50 passed, 0 failed
- `test/test_gamma_beta_upper_boundary.jl`: 97 passed, 0 failed
- `test/test_gamma_grouped_mode_search.jl`: 18 passed, 0 failed
- `test/test_gamma_cov_dispersion_routes_1450.jl`: 14 passed, 0 failed
- `test/test_gamma_x_identity.jl`: 7 passed, 0 failed
- `test/test_grouped_dispersion_beta_gamma.jl`: 24 passed, 0 failed
- `test/test_cov_mode_search_gamma.jl`: 41 passed, 0 failed
- `test/test_gamma_grouped_ci_y_floor.jl`: 7 passed, 0 failed
- `test/test_gamma_fit.jl`: 7 passed, 0 failed
- `test/test_gamma_laplace.jl`: 2 passed, 0 failed
- `test/test_gamma_logpdf_large_shape.jl`: 40 passed, 0 failed

Targeted total: 2285 passed, 0 failed, 0 errored. Full `Pkg.test()` was not
run in this slice.

`gamma_huge_cov` stayed at `logLik` `1112.6452192980034`, `α` `1.3529710333940145e8`,
`converged = true`.

## Consistency Audit

Docstring of `fit_gamma_gllvm_grouped_cov` now describes the restart. Tutorial
wording for the Gamma + X route is unchanged. `docs/dev-log/check-log.md` and
`AGENTS.md` were left untouched for this slice.

## GitHub Issue Maintenance

No issue comment. The draft PR references #1451.

## What Did Not Go Smoothly

The first DGP search used nested `for t, s` draws and missed the issue cell.
The parity comprehension order `[t, s]` reproduced `logLik` `-160.724`.
Resetting runaway shapes to 2 also returned to the ridge.

## Team Learning

A higher Laplace log-likelihood is not evidence that the twin basin is worse
when the extra value comes from interpolating a trait.

## Remaining Risks

- The issue cell can still keep one shape above `1e5` after the restart, as
  gllvmTMB does. The warn-only upper flag is unchanged.
- Accepting a restart only when the upper-group count falls assumes a genuine
  large shape climbs back above `1e5`. `gamma_huge_cov` did.
- Full suite and JET/Aqua were not run here.

## Known Limitations

The restart is on `fit_gamma_gllvm_grouped_cov` only. The no-X grouped Gamma
fitter is unchanged, including the USairpollution `manu` cell.

## Next Command

`OPENBLAS_NUM_THREADS=1 julia --project=. -e 'using Pkg; Pkg.test()'`

## Rose Verdict

Rose verdict: PASS WITH NOTES — targeted Gamma tests passed; full suite, JET,
and Aqua were not run; one issue-cell shape can remain above `1e5`.
