# After Task: parity miss_meta_V known-V Gaussian fit

## Goal

Pin the gllvmTMB Gaussian known-sampling-covariance fit (`meta_V` / `meta_known_V` plus `known_V`) on coefficients, standard errors, `sigma2`, and log-likelihood. No new public API.

## Implemented

`_fit_gaussian_known_v` (not exported) maximises the marginal

```math
y \sim N(X\beta,\ \sigma^2 I + V + 10^{-8} I)
```

under ML. The `1e-8` diagonal is gllvmTMB's Laplace `equalto` preparation (`R/fit-multi.R`). `meta_V` and `meta_known_V` both return a `MetaVTerm` and select this fit; the matrix is a separate argument, as `known_V` is in R. `σ² = exp(2 log_σ)` matches `log_sigma_eps`. Standard errors are the observed Hessian of the marginal negative log-likelihood in `(β, log_σ)`. `se_sigma2` is the delta method `2 σ² se(log_σ)`.

`@formula` does not desugar `meta_V`.

## Mathematical Contract

Same Gaussian marginal as the Laplace integral of `e ~ N(0, V + 1e-8 I)` plus independent observation noise `σ²`. Not REML. Not the `known_sigma_eps == 0` exact-pair route, which uses `V` without the ridge and does not estimate `σ`. Not `fit_gaussian_sources`.

## Files Changed

- `src/meta_v_fit.jl` — internal ML fit
- `src/GLLVModels.jl` — include only; no export
- `src/meta_v.jl` — docstrings point at the unexported fit
- `test/auto/test_parity_miss_meta_V.jl` — pin and refusals
- `test/fixtures/parity_miss_meta_V/` — generator, TOML, PROVENANCE
- `docs/src/api.md`, `docs/src/structured-dependence.md` — the fit is internal
- `docs/dev-log/check-log.md`

## Tests Added

`test/auto/test_parity_miss_meta_V.jl` now has 132 checks. The new pin compares four gllvmTMB fits (diagonal `meta_V`, the same data via `meta_known_V`, `block_V`, and `~ 0 + trait + x`). Refusals cover the wrong matrix size, non-finite `y`, asymmetry, rank-deficient `X`, and a matrix that stays indefinite after the ridge.

## Benchmark Numbers

Benchmarks: N/A. The fit is an `n × n` Cholesky outside the latent-variable hot path. The pin uses `n = 24`.

## R-Parity Verdict

Parity: within the scorecard comparator on coefficients, coefficient SEs, `sigma2`, `se(log_sigma_eps)`, delta-method `se(sigma2)`, and logLik.

| Quantity | max abs | max rel |
| --- | --- | --- |
| coefficients | 5.781e-6 | 1.579e-5 |
| coefficient SEs | 7.764e-7 | 2.406e-6 |
| sigma2 | 3.918e-6 | 5.121e-6 |
| se(log_sigma) | 2.828e-7 | 1.843e-6 |
| se(sigma2) | 1.635e-6 | 6.964e-6 |
| logLik | 4.347e-10 | 1.377e-11 |

Comparator: `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`. ML versus ML, Laplace versus the exact Gaussian marginal of that Laplace model. No ADEMP cell.

## JET / Allocs / Aqua Verdicts

- JET: not run
- Allocs: not run — not a hot path
- Aqua: not run — no new export

## Checks Run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4
julia --project=. --startup-file=no -e 'include("test/auto/test_parity_miss_meta_V.jl")'
# 132 passed, 0 failed, 0 errored
#   markers 8, block_V fixture 22, closed form and refusals 22,
#   known-V fit 74, known-V refusals 6
```

Julia 1.10.10. R 4.3.3. gllvmTMB 0.9.1 at `79f276a56ed3c2c48fadc38c96e6e0feb514a668`. TMB 1.9.25. `TMB::openmp(1)`.

## Consistency Audit

No README, CLAUDE.md, or export-list edit. `docs/src/api.md` and `docs/src/structured-dependence.md` say the fit exists and is not exported, and that `@formula` does not desugar `meta_V`.

## GitHub Issue Maintenance

No issue action. Follow-up on draft PR #1665. The scorecard branch was not edited.

## What Did Not Go Smoothly

A covariate simulation that reset the RNG reused the covariate as the noise, so `sigma2` sat on the boundary and its standard error was unusable. The generator now lets one seed stream build the covariate and the noise. The first diagonal and block fits were interior either way.

## Team Learning

Pin `log_sigma_eps` and `sigma2` on data where the residual is not on the boundary. A boundary `log_sigma` standard error is not a comparable quantity.

## Remaining Risks

- Callers cannot reach the fit without an unexported name.
- `@formula` still does not accept `meta_V`.
- Full suite, JET, and Aqua were not run.
- The Poisson known-V path (log-predictor covariance, not response sampling covariance) is not fitted.

## Known Limitations

The public entry point and the formula grammar are unchanged. `type = "proportional"` is still refused by the marker constructor.

## Next Command

Decide whether to export the fitter, then wire `@formula` only under that decision.

## Rose Verdict

Rose verdict: PASS WITH NOTES — Gaussian ML coefficients, SEs, sigma2, and logLik are pinned; the fitter is unexported; full suite, JET, and Aqua were not run.
