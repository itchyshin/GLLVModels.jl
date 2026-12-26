# After Task: Formula Beta/Gamma/Ordinal covariate predict (#1529)

## Goal

Give `@formula` Beta, Gamma, and Ordinal covariate fits the same `predict` surface as `GllvmCovFit`: in-sample `predict(fit, Y, X)`, keyword `X`, and population-level new-site `predict(fit, X)`.

## Implemented

`BetaGroupedCovFit`, `GammaGroupedCovFit`, and `OrdinalPerTraitCovFit` already had in-sample `predict(fit, Y, X)` on `origin/main`. This change adds keyword `predict(fit, Y; X = X)` matching `GllvmCovFit` after #1457, and new-site `predict(fit, X)` at the latent prior mean `z = 0`. Omitting `X` throws `ArgumentError`. Defaults stay `:response` for Beta/Gamma and `:class` for Ordinal.

## Mathematical Contract

In-sample: `η = β + Xγ + Λẑ` at the Laplace mode. New-site: `η = β + Xγ` with `z = 0`. Response means use `linkinv(link, η)`. Ordinal class/prob uses the existing per-trait cutpoint probabilities.

## Files Changed

- `src/families/grouped_cov_postfit.jl`
- `src/families/grouped_dispersion.jl`
- `src/GLLVModels.jl`
- `test/auto/test_formula_cov_predict_1529.jl`
- `test/test_grouped_cov_predict.jl`
- `news/formula-cov-predict-1529.md`
- `docs/dev-log/after-task/2026-12-24-formula-cov-predict-1529.md`

## Tests Added

`test/auto/test_formula_cov_predict_1529.jl` (42 assertions). The tests failed on `origin/main` for keyword `X` and new-site `predict(fit, X)`, compare new-site `:link` to `β + Xγ`, and check the missing-`X` `ArgumentError`.

## Benchmark Numbers

N/A — no hot-path change.

## R-Parity Verdict

Parity: N/A — change does not touch the parity surface.

## JET / Allocs / Aqua Verdicts

- JET: not run — post-fit dispatch only
- Allocs: not run — post-fit dispatch only
- Aqua: not run — no export or dependency change

## Checks Run

Julia 1.10.14, `OPENBLAS_NUM_THREADS=1`:

- `julia --project=. test/auto/test_formula_cov_predict_1529.jl`: 42 passed, 0 failed
- `julia --project=. test/auto/test_news_fragments.jl`: 1948 passed, 0 failed
- `julia --project=. test/test_grouped_cov_predict.jl`: 22 passed, 0 failed
- `julia --project=. test/test_postfit.jl`: 1106 passed, 0 failed
- `julia --project=. test/test_nb_beta_x_identity.jl`: 14 passed, 0 failed
- `julia --project=. test/test_gamma_x_identity.jl`: 7 passed, 0 failed
- `julia --project=. test/test_ordinal_x_identity.jl`: 21 passed, 0 failed
- `julia --project=. test/test_ordinal_postfit_eltype.jl`: 62 passed, 0 failed
- `julia --project=. test/test_gamma_cov_dispersion_routes_1450.jl`: 14 passed, 0 failed
- `julia --project=. test/test_grouped_dispersion_beta_gamma.jl`: 24 passed, 0 failed
- `julia --project=. test/auto/test_postfit_1439.jl`: 33 passed, 0 failed

Full `Pkg.test()` was not run in this slice.

## Consistency Audit

Issue #1529 repro on `origin/main` @ `205532c08`: in-sample positional `predict` already succeeded; keyword `X` and `predict(fit, X)` failed. After the change those three formula routes succeed.

## GitHub Issue Maintenance

No issue comment. Draft PR refs #1529.

## What Did Not Go Smoothly

In-sample positional predict was already on main from PR #1540; the remaining gaps were keyword `X` and new-site prediction.

## Team Learning

When a sibling post-fit keyword lands (`GllvmCovFit` #1457), grouped covariate fit types need the same keyword form.

## Remaining Risks

- `NBGroupedCovFit` new-site `predict(fit, X)` is still missing (#1192).
- Full package suite was not run here.

## Known Limitations

New-site prediction is population-level (`z = 0`). Residuals for these covariate fits remain outside this slice (#1149).

## Next Command

`OPENBLAS_NUM_THREADS=1 julia --project=. test/auto/test_formula_cov_predict_1529.jl`

## Rose Verdict

Rose verdict: PASS WITH NOTES — targeted tests passed; full `Pkg.test()` not run; #1192 remains for NB new-site predict.
