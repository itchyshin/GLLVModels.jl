# After Task: Beta missing-predictor multi-start mode search (refs #2103)

## Goal

Make the Beta missing-predictor per-site mode search return the higher mode on the bimodal site `y = [0.013, 0.98]`, `Beta(10, 1)`, while ordinary one-mode sites keep their previous value.

## Implemented

The default search still starts at the prior mean and still uses the #1717 rescue when Newton meets a saddle. For Beta, extra starts then run when a response is `≤ 0.05` or `≥ 0.95`, when the default mode has a negative observed weight, or when that Hessian is not positive definite. The extra starts sit at ±2 prior standard deviations along each coordinate of `(z, x_missing)`, plus the two opposite corners. A restart replaces the current mode only when it is positive definite and its log-posterior is higher by more than rounding. Other families are unchanged. The public API is unchanged.

## Mathematical Contract

The Laplace site value uses the joint mode of the log-posterior of `(z, x_missing)`. When that posterior has two modes, the higher log-posterior mode is the better Laplace centre. On the issue site the two modes are `z = 2.5116`, `x = 1.2558` (log-posterior `-45.535`) and `z = -2.8306`, `x = -1.4153` (log-posterior `-42.853`).

## Files Changed

- `src/missing_predictor_poisson.jl` — extra-start helpers; `_mode_xs` multi-start for Beta.
- `src/missing_predictor_multi.jl` — same multi-start on `_mode_mi`.
- `test/test_missing_predictor_multi.jl` — the bimodal site now expects the higher mode.
- `test/auto/test_beta2103_mode_starts.jl` — focused regression.
- `news/missing-predictor-beta-mode-starts-2103.md` — news fragment.
- `docs/dev-log/after-task/2026-12-24-beta-missing-predictor-mode-starts-2103.md` — this report.

## Tests Added

Fourteen assertions in `test/auto/test_beta2103_mode_starts.jl`.

- The issue site returns the higher mode and the higher Laplace value on both the scalar and `q = 1` paths. Failed on unfixed source, which returned the lower mode. Independent-calculation clause: log-posterior at the returned mode matches the higher-mode value.
- An ordinary Beta site keeps the plain-Newton mode to the last bit and the previous Laplace value.
- The extra-start gate is off for a moderate Beta response and on for the issue site. Poisson `q = 1` still matches the scalar path.

The existing pin in `test/test_missing_predictor_multi.jl` was updated from the lower mode to the higher mode. Tolerances were not widened.

## Benchmark Numbers

Julia 1.10.14, `OPENBLAS_NUM_THREADS=1`. Mode search, 2000 calls:

- ordinary Beta site `[0.62, 0.35, 0.48]`: 0.122 s before, 0.116 s after (gate skips extra starts)
- bimodal issue site: 0.454 s before, 1.102 s after (extra starts run)
- ordinary `fit_gllvm_mi(Beta(8), …)` with 60 sites, 4 missing predictors, 0 extreme cells: 0.149 s, `logLik = 56.813`, `converged = true`

## R-Parity Verdict

Parity: N/A — change does not touch the Gaussian closed-form parity surface. No paired `gllvmTMB` run.

## JET / Allocs / Aqua Verdicts

- JET: not run.
- Allocs: not run.
- Aqua: not run. No `Project.toml`, export, or dependency change.

## Checks Run

Julia 1.10.14. `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1`.

Unfixed source, issue site: `_mode_xs` returned `z = 2.5115781438676366`, `x = 1.2557890719338183`, Laplace `-46.424835322227224`, log-posterior `-45.535252968811605`.

After the change:

- `test/auto/test_beta2103_mode_starts.jl`: 14 passed, 0 failed, 0 errored
- `test/test_missing_predictor_multi.jl`: 46 passed, 0 failed, 0 errored
- `test/test_missing_predictor_poisson.jl`: 6 passed, 0 failed, 0 errored
- `test/test_missing_predictor_dispersion.jl`: 15 passed, 0 failed, 0 errored
- `test/test_missing_predictor_fiml.jl`: 76 passed, 0 failed, 0 errored
- `test/test_missing_predictor_phylo.jl`: 14 passed, 0 failed, 0 errored
- `test/test_missing_predictor_z.jl`: 6 passed, 0 failed, 0 errored
- `test/auto/test_mi_mode_overshoot_f817.jl`: 14 passed, 0 failed, 0 errored

`Pkg.test()` was not run.

## Consistency Audit

Searched `test`, `src`, `news`, `docs/src`, and `README.md` for `does not look for it` and `search is local and does not`. The old pin comment in `test/test_missing_predictor_multi.jl` was updated. `news/missing-predictor-beta-mode-1717.md` still records the #1717 local-search limitation; the new fragment supersedes that limitation. `docs/dev-log/check-log.md` and `AGENTS.md` were not edited.

## GitHub Issue Maintenance

No issue comment. The draft PR is the review surface for the start-selection choices.

## What Did Not Go Smoothly

Always-on extra starts made the ordinary Beta mode search about ten times slower, so the extra starts are gated. The 0.05 / 0.95 gate is a design choice for review: a bimodal site whose responses all sit inside `(0.05, 0.95)` and whose default mode has only positive weights would still keep the default mode.

## Team Learning

A local mode search that is already correct on unimodal sites can still pick the wrong basin; extra starts need a keep-unless-better rule so one-mode sites stay bit-identical.

## Remaining Risks

- Choosing the highest mode can make the Laplace value jump when the winning mode changes during a fit. The previous local search could already jump when the basin of attraction changed.
- The extra-start gate can miss a second mode on a site with moderate responses and positive default weights.
- `Pkg.test()`, JET, Allocs, and Aqua were not run.
- `docs/dev-log/check-log.md` was left unchanged, as instructed.

## Known Limitations

The search still returns one mode, not a mixture of modes. Extra starts are Beta-only. Other missing-predictor families keep the single prior-mean start.

## Next Command

`OPENBLAS_NUM_THREADS=1 julia --project=. -e 'using Test; include("test/auto/test_beta2103_mode_starts.jl"); include("test/test_missing_predictor_multi.jl")'`

## Rose Verdict

Rose verdict: PASS WITH NOTES — the issue site now returns the higher mode, ordinary sites keep their value, and the extra-start gate plus possible mode-switch jumps remain for review.
