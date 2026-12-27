# After Task: parity miss_meta_V (block_V)

## Goal

Add the gllvmTMB known-sampling-covariance helpers `block_V`, `meta_V`, and `meta_known_V`, and pin `block_V` to R.

## Implemented

`block_V` builds the block-diagonal sampling matrix the same way as gllvmTMB `R/two-stage.R`: compound-symmetric blocks `D^{1/2} R D^{1/2}` within a study, zeros across studies, and a refusal when a block is not positive definite (`rho > -1/(m-1)`). `meta_V` and `meta_known_V` return a `MetaVTerm` marker. `meta_known_V` warns once. The constructor refuses `type = "proportional"`. No fitter adds `V` to a marginal covariance.

## Mathematical Contract

For study `s` with sampling variances `v` and within-study correlation `rho`,

```math
V_s = \mathrm{diag}(v)^{1/2} R_s \mathrm{diag}(v)^{1/2},
```

where `R_s` is compound symmetric with off-diagonal `rho`. This is the sampling matrix gllvmTMB documents for `meta_V` / `equalto`. It is not a phylogenetic covariance and not the Kronecker source model in `fit_gaussian_sources`.

## Files Changed

- `src/meta_v.jl` — builders and markers
- `src/GLLVModels.jl` — include and exports
- `test/auto/test_parity_miss_meta_V.jl` — fixture, closed form, refusals
- `test/fixtures/parity_miss_meta_V/` — R generator, TOML values, PROVENANCE
- `docs/src/api.md`, `docs/src/structured-dependence.md` — experimental entries
- `docs/dev-log/check-log.md` — this run

## Tests Added

`test/auto/test_parity_miss_meta_V.jl` (52 checks). The fixture compares every matrix entry to gllvmTMB output (independent R calculation). The refusal tests cover malformed input and the positive-definite bound.

## Benchmark Numbers

Benchmarks: N/A — no hot-path change. `block_V` is an `n × n` builder outside the likelihood.

## R-Parity Verdict

Parity: machine precision on `block_V` matrices (max abs diff 0, max rel diff 0 on 10 cases). The known-V Gaussian fit was not compared. No ADEMP cell.

## JET / Allocs / Aqua Verdicts

- JET: not run — new pure builders; full `Pkg.test` was not run
- Allocs: not run — not a hot path
- Aqua: not run — exports gained docstrings; `Aqua.test_all` lives in the test environment

## Checks Run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4
julia --project=. --startup-file=no -e 'include("test/auto/test_parity_miss_meta_V.jl")'
# 52 passed, 0 failed, 0 errored
julia --project=. --startup-file=no -e 'include("test/test_spatial_cov.jl")'
# 409 passed, 0 failed, 0 errored, 44.3s
```

Julia 1.10.10. R fixture: R 4.3.3, cli 3.6.6, gllvmTMB 0.9.1 source `1763c294b874ef2eb55dac73383d157d5200b7f5`.

## Consistency Audit

No README or CLAUDE.md edit. `docs/src/api.md` and `docs/src/structured-dependence.md` say the fit is not wired. No `API_STABLE` / `API_EXPERIMENTAL` symbol exists in the repo.

## GitHub Issue Maintenance

No issue action. The scorecard row is on PR #1649, which this lane does not comment on. No open PR already covered `miss_meta_V`.

## What Did Not Go Smoothly

`@warn maxlog` is not applied by `TestLogger`, so the once-per-session warning cannot be asserted as silent on the second call inside `@test_logs`. The fit route is a separate Gaussian marginal (`Σ = σ² I + V`) and was left out of this slice.

## Team Learning

A scorecard row that names both a matrix helper and a fit keyword should pin the helper first and say explicitly when the fit is still absent.

## Remaining Risks

- Users can call `meta_V` and reasonably expect a fit. The docstrings say there is none.
- Full suite, JET, and Aqua were not run.
- README was not updated. The API page and structured-dependence page were.
- `type = "proportional"` errors on the Julia constructor. A direct R call does not; the R formula parser does.

## Known Limitations

`block_V` does not fit a model. `known_V` / `equalto` (trait intercepts plus a residual variance, with `V` added to the marginal covariance) is not implemented. `fit_gaussian_sources` is a different model and was not wired to this matrix.

## Next Command

Wire the exact Gaussian known-V marginal and pin its log-likelihood to gllvmTMB, or leave the row partial.

## Rose Verdict

Rose verdict: PASS WITH NOTES — matrix parity is pinned; the known-V fit, full suite, JET, Aqua, and README are still open.
