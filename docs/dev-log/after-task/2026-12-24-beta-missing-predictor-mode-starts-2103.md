# After Task: Beta missing-predictor multi-start mode search (refs #2103)

## Goal

Make the Beta missing-predictor per-site mode search return the higher mode on the bimodal site `y = [0.013, 0.98]`, `Beta(10, 1)`, while ordinary one-mode sites keep their previous value.

## Implemented

Revised on 2026-12-25 to the maintainer's ruling: add starts only after a negative weight.

The first search still starts at the prior mean and still uses the #1717 rescue when Newton meets a saddle. For Beta, extra starts run only when that search met a negative observed weight. They sit at ±2 prior standard deviations along each coordinate of `(z, x_missing)`, plus the two opposite corners, and go straight to the damped search that the rescue uses. A restart replaces the current mode only when it is positive definite and its log-posterior is higher by more than rounding. Other families and the public API are unchanged.

The first version of this change also ran the starts when a response was `≤ 0.05` or `≥ 0.95`, and it ran plain Newton steps from each start. Both are gone: the first by the ruling, the second because plain Newton can cycle for 100 steps where a weight is negative.

## Mathematical Contract

The Laplace site value uses the joint mode of the log-posterior of `(z, x_missing)`. When that posterior has two modes, the higher log-posterior mode is the better Laplace centre. On the issue site the two modes are `z = 2.5116`, `x = 1.2558` (log-posterior `-45.535`) and `z = -2.8306`, `x = -1.4153` (log-posterior `-42.853`).

## Files Changed

- `src/missing_predictor_poisson.jl`: `_mi_beta_restarts`; `_mode_xs` calls it after a negative weight.
- `src/missing_predictor_multi.jl`: the same in `_mode_mi`.
- `test/test_missing_predictor_multi.jl`: the bimodal site now expects the higher mode.
- `test/auto/test_beta2103_mode_starts.jl`: focused regression.
- `news/missing-predictor-beta-mode-starts-2103.md`: news fragment.

## Tests Added

`test/auto/test_beta2103_mode_starts.jl`, 37 assertions.

- The issue site returns the higher mode and the higher Laplace value on the scalar and the `q = 1` path. The unfixed source returns the lower mode.
- An ordinary Beta site keeps the plain-Newton mode to the last bit.
- Two sites with responses near 0 or 1 and positive weights keep the result of the first search to the last bit.
- Poisson `q = 1` still matches the scalar path.
- A predictor variance of 0, 1e-320 or infinity gives a value that is not finite, not an error, on both paths; one fit that reached such a variance returns.

The pin in `test/test_missing_predictor_multi.jl` moved from the lower mode to the higher mode. No tolerance was widened.

## Benchmark Numbers

Totoro, Julia 1.10.12, one thread, shared machine.

- 16 ordinary `fit_gllvm_mi` Beta fits (phi 2 and 10, loadings 0.5 and 1.5): the same logLik to 8 decimals and the same `converged` as before the change, and times within about 25% of before in both directions. The first version of the change took 1.4 to 19 times as long on these fits.
- 16,000 sites simulated from the model: a negative weight was met on 1.5% to 2.7% of them with loadings 0.5 and on 17% to 18% with loadings 1.5. The extra starts moved no mode there.
- 27,000 sites whose responses were drawn without regard to the model, so that they fit badly: 19,456 met a negative weight. Against the best of 81 slow searches, the first search ended at a lower mode on 291 of them, and the six extra starts left 17.
- 40 fits with many responses near 0 or 1 (precision 0.5, loadings 2.5) took 47 s against 28 s before the change (one run, in the review), with almost the same logLik.

## R-Parity Verdict

Parity: N/A — change does not touch the Gaussian closed-form parity surface. No paired `gllvmTMB` run.

## JET / Allocs / Aqua Verdicts

- JET: not run.
- Allocs: not run.
- Aqua: not run. No `Project.toml`, export, or dependency change.

## Checks Run

Totoro, Julia 1.10.12 and 1.13.1, `--check-bounds=yes`, one thread: `test/auto/test_beta2103_mode_starts.jl` and `test/test_missing_predictor_multi.jl` pass on both. The other missing-predictor files are listed in `2026-12-25-boundary-verdicts-items-17-18-24.md`. The full suite was not run.

## Consistency Audit

Searched `test`, `src`, `news`, `docs/src`, and `README.md` for `does not look for it` and `search is local and does not`. The old pin comment in `test/test_missing_predictor_multi.jl` was updated. `news/missing-predictor-beta-mode-1717.md` still records the #1717 local-search limitation; the new fragment supersedes that limitation. `docs/dev-log/check-log.md` and `AGENTS.md` were not edited.

## GitHub Issue Maintenance

No issue comment.

## What Did Not Go Smoothly

The first version made ordinary fits several times slower. A rewrite then never kept a restart, because an inner function overwrote the outer log-posterior; the issue-site tests caught it.

## Team Learning

A local mode search that is already correct on unimodal sites can still pick the wrong basin; extra starts need a keep-unless-better rule so one-mode sites stay bit-identical.

## Remaining Risks

- Choosing the highest mode can make the Laplace value jump when the winning mode changes during a fit. The previous local search could already jump when the basin of attraction changed.
- A site with two modes whose first search meets only positive weights keeps the first mode. The ruling accepts this.
- Six starts do not find every higher mode (17 of 291 left in the badly fitting sites above).
- `Pkg.test()`, JET, Allocs, and Aqua were not run.

## Known Limitations

The search still returns one mode, not a mixture of modes. Extra starts are Beta-only. Other missing-predictor families keep the single prior-mean start.

## Next Command

`OPENBLAS_NUM_THREADS=1 julia --project=. -e 'using Test; include("test/auto/test_beta2103_mode_starts.jl"); include("test/test_missing_predictor_multi.jl")'`

## Rose Verdict

Rose verdict: PASS WITH NOTES. The issue site returns the higher mode and ordinary sites keep their value. Mode-switch jumps and the missed cases above remain.
