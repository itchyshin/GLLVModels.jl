# After Task: predict_missing / imputed modelled-predictor parity

## Goal

Add a deterministic numeric twin for scorecard row `ext_predict_missing_imputed` (refs #1649), and fix any small `predict_missing` / `imputed` / `impute_model` defect that twin exposed.

## Implemented

`predict_missing` on a modelled-missing-predictor `NamedTuple` used to call `predict` and raise `MethodError`. A `fit_gaussian_mi_fiml` result now has `predict_missing(fit, x; y, Z, level)`, which returns the plug-in conditional Gaussian law of the site-level predictor. `imputed(fit, x)` is unchanged (`status = :se_not_computed`, `NaN` standard errors, estimates equal to `eblup_x`). `imputed(fit, x; y)` fills missing entries from that same conditional mean and standard error. Observed `x` stays the recorded value with standard error 0. `fit_gllvm_mi` and phylogenetic missing-predictor fits are refused with `ArgumentError`. `src/missing_predictor_phylo.jl`, `miss_control.jl`, and the FIML / Poisson / multi fitters were not edited.

## Mathematical Contract

Site model: `x_s ~ N(μ_x + Z_s γ, σ_x²)`, `y_s = a + b_x x_s 1 + Λ η_s + ε_s`, `η_s ~ N(0, I)`, `ε_s ~ N(0, σ_eps² I)`. For observed traits `o` at a missing site,

```
Σ_oo = Λ_o Λ_oᵀ + σ_eps² I + b_x² σ_x² 11ᵀ
E[x | y_o] = m + b_x σ_x² 1ᵀ Σ_oo⁻¹ (y_o − a_o − b_x m)
Var(x | y_o) = σ_x² − (b_x σ_x²)² 1ᵀ Σ_oo⁻¹ 1
```

with `m = μ_x + Z_s γ`. No observed traits gives the covariate marginal `(m, σ_x²)`. This is the closed-form joint Gaussian of the FIML missing-predictor model, not a TMB `sdreport` random-effect standard error and not the experimental response `se=` routes. The interval is the plug-in normal interval at `level` (default 0.95).

## Files Changed

- `src/postfit_tables.jl` — site-level `predict_missing`, optional `y` on `imputed`, `ArgumentError` instead of `MethodError` for MI `NamedTuple`s on the response-matrix method.
- `test/auto/test_parity_predict_missing_imputed.jl` — new twin.
- `docs/src/postfit-tables.md` — the two helpers, including the unchanged no-`y` contract.
- `docs/dev-log/after-task/2026-12-18-predict-missing-imputed-parity.md` — this report.

`docs/dev-log/check-log.md` and `AGENTS.md` were not updated: the task forbade those files.

## Tests Added

`test/auto/test_parity_predict_missing_imputed.jl` (484 assertions, 0 failures). It compares the conditional mean and variance to an independent Schur complement of the joint covariance, and the one-trait case to the scalar formula (independent-calculation clause). It also checks malformed inputs (`ArgumentError` clause) and a real `miss_control` / `impute_model` / `fit_gaussian_mi_fiml` fit, including formula-name and column-order invariance (neighbouring-feature clause). A 40,000-draw Monte Carlo check of the same law is included.

## Benchmark Numbers

Benchmarks: N/A — no hot-path change. The new methods run once after a fit, over sites, and do not sit in the likelihood or the optimizer.

## R-Parity Verdict

Parity: within tolerance on the conditional mean. On one deterministic `fit_gaussian_mi_fiml` design the plug-in mean matches both the independent Schur complement and `eblup_x` at absolute tolerance `1e-8` (synthetic parameters match at `1e-10`). The standard error is the plug-in conditional standard deviation. gllvmTMB's `imputed()` standard errors come from `sdreport` and are not reproduced. Scorecard row `ext_predict_missing_imputed` was `NOT_RUN` on 16 Dec because the harness had no modelled-missing-predictor fit.

## JET / Allocs / Aqua Verdicts

- JET: not run — targeted numeric tests only; no export or dependency change.
- Allocs: not run — post-fit helper, not an inner-loop kernel.
- Aqua: not run — `Project.toml` and exports are unchanged.

## Checks Run

Julia 1.10.10 (`$HOME/julia/bin/julia`).

```
julia --project=. -e 'include("test/auto/test_parity_predict_missing_imputed.jl")'
```

142 passed, 0 failed, 0 errored; then 342 passed, 0 failed, 0 errored.

```
julia --project=. -e 'include each of the files below'
```

| File | Result |
| --- | --- |
| `test/test_predict_missing_p1.jl` | 15 passed, 0 failed |
| `test/test_postfit_tables.jl` | 626 passed, 0 failed |
| `test/test_data_twins_2_p1.jl` | 32 passed, 0 failed |
| `test/test_missing_predictor_z.jl` | 6 passed, 0 failed |
| `test/test_mi_fitter.jl` | 5 passed, 0 failed |
| `test/auto/test_parity_miss_miss_control.jl` | 34 passed and 13 passed, 0 failed |
| `test/auto/test_parity_miss_miss_control_response.jl` | 36 passed, 0 failed |
| `test/test_missing_predictor_fiml.jl` | 10 passed and 60 passed, 0 failed |
| `test/test_missing_predictor_poisson.jl` | 3 passed and 3 passed, 0 failed |

The FIML file needs `StableRNGs` from `test/Project.toml`. It was run with that package stacked on `LOAD_PATH`, not by editing `Project.toml`. The full `test/runtests.jl` suite was not run.

## Consistency Audit

`rg "se_not_computed|predict_missing\\(fit, x" docs/src/postfit-tables.md` matches the updated paragraphs. README, `CLAUDE.md`, and `docs/PERF-plus-design.md` were not edited and do not describe this helper's standard errors.

## GitHub Issue Maintenance

No issue action. The task is a draft numeric twin for the open scorecard row and says not to close #1649.

## What Did Not Go Smoothly

`graft` is not on `PATH` in this environment, so the implementation was located by search. The first test run errored before the fitted workflow (`MissControl` is not exported); the ambiguity check now uses `GLLVModels.MissControl` and `GLLVModels.ImputeModel`. The rerun passed.

## Team Learning

Keep the modelled-predictor conditional law in the post-fit helper, and keep the FIML fitter's Woodbury `eblup_x` as the quantity the no-`y` table already promises.

## Remaining Risks

- The full core suite and Aqua/JET were not run.
- Plug-in conditional standard errors are not gllvmTMB `sdreport` standard errors. A reader who wants those still has no joint Hessian on the Gaussian FIML result.
- `docs/dev-log/check-log.md` and the `AGENTS.md` phase snapshot were left unchanged because the task forbade those files.

## Known Limitations

`predict_missing(fit, x; y)` accepts only a site-level `fit_gaussian_mi_fiml` result (vector `a`, `μ_x`, `γ`, `eblup_x`). Phylogenetic missing-predictor fits and `fit_gllvm_mi` (no conditional mode) raise `ArgumentError`. `response = "drop"` shortens `eblup_x` to retained sites; the caller passes `y` and `x` on those sites. The default `imputed(fit, x)` still reports `NaN` standard errors.

## Next Command

None for this slice. The maintainer can run `julia --project=. test/runtests.jl` when a full-suite receipt is wanted.

Rose verdict: PASS WITH NOTES — targeted twins are green, including the pre-existing `imputed` NaN contract; full suite, JET, and Aqua were not run, and conditional standard errors are plug-in rather than `sdreport`.
