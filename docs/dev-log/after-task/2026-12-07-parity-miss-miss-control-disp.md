# After-task: miss_miss_control per-trait dispersion pins

Date: 2026-12-07. Lane 63, follow-up on draft #1671. Branch `cursor/parity-1205-miss-miss-control-f838`. No `src/` change.

## Goal

Pin the NB2, Gamma, and Beta missing-response include and drop cells of scorecard row `miss_miss_control` against gllvmTMB's per-trait dispersion, using a fitter that already estimates one dispersion per trait.

## Implemented

`fit_gllvm_mi` still packs one scalar dispersion and has no `disp_group` argument, so the missing-predictor `mi(x)` cells stay unpinned. The grouped fitters already accept `disp_group = :species` and a response mask from `missing` in `Y`. The new test calls

```julia
fit_gllvm(Y; family, K = 1, disp_group = :species)
```

once per family on the full matrix (11 missing cells, one site missing every trait) and compares that fit to both R policies. R uses `value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE)`, `unit = "site"`, `gllvmTMBcontrol(se = FALSE)`, and `miss_control(response = "include")` or `"drop"`. Families: `nbinom2()`, `Gamma(link = "log")`, `Beta(link = "logit")`. Loadings are sign-aligned on trait 1. Standard errors are not returned by these fits and were not requested.

## Mathematical Contract

Laplace marginal, same integration rule on both sides. Comparator `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`. An all-missing site contributes a zero Laplace term (weight matrix 0, `logdet I = 0`), so one masked Julia fit can match both R policies when they found the same mode.

## Files Changed

- `test/auto/test_parity_miss_miss_control_disp.jl`
- `test/fixtures/parity_miss_miss_control/generate_miss_miss_control_disp.R`
- `test/fixtures/parity_miss_miss_control/PROVENANCE_disp.md`
- `test/fixtures/parity_miss_miss_control/{nb2,gamma,beta}_{y_sites,include_r_estimates,drop_r_estimates}.csv`
- `docs/dev-log/check-log.md`
- this report

No `src/`, no existing pin, no tolerance, no default.

## Tests Added

`test/auto/test_parity_miss_miss_control_disp.jl`, 65 assertions. It compares the likelihood and coefficients to an independent gllvmTMB fit and covers the missing-response path (11 `missing` cells, one empty site). Seeds 1501 / 1502 / 1503 were not redrawn.

## Benchmark Numbers

N/A — no hot-path change. Tests and fixtures only.

## R-Parity Verdict

Parity: within the scorecard comparator on every asserted quantity. R 4.3.3, gllvmTMB 0.9.1 git `79f276a56ed3c2c48fadc38c96e6e0feb514a668`, TMB `openmp(1)`. Julia 1.10.10.

Gamma, include and drop, 10/10. Largest absolute difference `9.028e-6` (include `phi.t3`). Largest relative difference `6.678e-6` (include `L.1`). logLik absolute differences `2.537e-10` and `2.117e-10`.

NB2, both policies, coefficients, `phi.t3`, loadings, and logLik. `phi.t3` absolute differences `3.303e-6` (include) and `2.715e-6` (drop). logLik absolute differences `1.366e-8` and `1.679e-8`. `phi.t1` and `phi.t2` are not asserted: both sides sit past `1e8` (Julia `2.298e12` and `6.699e10`; R include `1.778e8` and `3.208e11`; R drop `1.571e8` and `1.660e9`) and disagree. The fitter warns that groups 1 and 2 are at the Poisson limit and still reports `converged = true`.

Beta, both policies, coefficients, `phi.t1`, `phi.t2`, and loadings. Drop logLik absolute difference `9.668e-7` (Julia `41.02492424357052`, R `41.0249232768148`). Largest asserted absolute difference `6.534e-6` (include `traitt3`). `phi.t3` is not asserted (Julia `6.370e12`, R include `5.327e14`, R drop `2.590e7`). The include logLik is not asserted: gllvmTMB warns that the returned `127.284334693314` is not the Laplace value (AGHQ refit stalled); Julia's Laplace matches the drop logLik.

## JET / Allocs / Aqua Verdicts

- JET: not run — no source change.
- Allocs: not run — no hot path.
- Aqua: not run — no export or `Project.toml` change.

## Checks Run

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4`.

- `test/auto/test_parity_miss_miss_control_disp.jl`: 65 passed, 0 failed, 24.8s.
- Same process, neighbors: `test_parity_miss_miss_control.jl` 34 passed and 13 passed; `test_parity_miss_miss_control_discrete.jl` 12 passed and 13 passed; `test_parity_miss_miss_control_response.jl` 33 passed. 0 failed.

Full `Pkg.test` was not run.

## Consistency Audit

No README, CLAUDE.md, `docs/src/`, or capability-matrix edit. The new test file states, in its header, which quantities are not asserted. No status claim was added.

## GitHub Issue Maintenance

No issue opened or commented on. This continues draft #1671; a PR comment records the pins and the DECISIONS items. The lane forbids comments on other PRs.

## What Did Not Go Smoothly

`fit_gllvm_mi` cannot match gllvmTMB's per-trait dispersion, so the original `mi(x)` comparison is the wrong cell. The comparable cell is the grouped missing-response fit. NB2 traits 1–2 and Beta trait 3 have a flat dispersion direction; include and drop in R already disagree with each other there, and Julia lands elsewhere on the same plateau. Beta's include logLik is a warned non-Laplace number. Those quantities stay out of the assertions. The comparator was not widened and the seeds were not redrawn.

## Team Learning

When a scorecard family defaults to per-trait dispersion, check the grouped fitter before concluding that the missing-predictor fitter is the only route.

## Remaining Risks

- `mi(x)` plus per-trait dispersion is still unpinned, because `fit_gllvm_mi` has one scalar dispersion and no `disp_group`.
- NB2 `phi.t1` / `phi.t2` and Beta `phi.t3` are boundary quantities and are not pinned.
- The Beta include logLik is not the Laplace objective and is not pinned.
- Full suite, Aqua, and JET were not run.

## Known Limitations

This does not add `disp_group` to `fit_gllvm_mi`, and it does not add `miss_control` to the grouped fitters. Row `miss_miss_control` stays PARTIAL.

## Next Command

none — the comparable cells are pinned on draft #1671. A later engine slice would be needed before an `mi(x)` per-trait pin.

## Rose Verdict

Rose verdict: PASS WITH NOTES — Gamma is fully pinned and NB2/Beta are pinned off the Poisson-limit and non-Laplace quantities; `fit_gllvm_mi` still has no per-trait dispersion, so the `mi(x)` cells stay open; no API, default, tolerance, or source change; full suite, Aqua, and JET were not run.
