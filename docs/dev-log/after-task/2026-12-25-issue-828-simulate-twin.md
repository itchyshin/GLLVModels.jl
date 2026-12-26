# After Task: Issue 828 default simulate twin

## Goal

Find whether the POST-SIMULATE-DEFAULT Monte-Carlo twin fails 7 of 40 alternative Julia seeds because R's default `simulate()` differs from Julia's, or because the stored R sample is an unusual draw.

## Implemented

No engine change. On the recorded fixture, Julia `simulate(fit::PoissonFit, n)` already redraws `z ~ N(0, I)` and matches the Poisson-lognormal moments of the fitted model. R's default path at the P1 pin, and in current gllvmTMB source, is the same unconditional redraw. The seed-77, B = 400 R fixture sits about 2 to 3.4 Monte-Carlo standard errors above those analytic moments on several trait means and covariances. A new auto test pins the Julia default simulator to the analytic moments and keeps a conditional-draw discrimination control. The original N4 rule, seed, fixture and tolerances are unchanged.

## Mathematical Contract

For a one-factor Poisson GLLVM, `y_t | z ~ Poisson(exp(β_t + λ_t z))` with `z ~ N(0, 1)`:

- `E[y_t] = exp(β_t + λ_t² / 2)`
- `Cov(y_i, y_j) = E[y_i] E[y_j] (exp(λ_i λ_j) - 1) + 1_{i=j} E[y_i]`

Default `simulate` draws from this marginal law. Conditional draws at the fitted Laplace means do not.

## Files Changed

- `test/auto/test_issue_828_simulate_twin.jl`
- `docs/dev-log/after-task/2026-12-25-issue-828-simulate-twin.md`

## Tests Added

16 assertions in `test/auto/test_issue_828_simulate_twin.jl`. They compare Julia default draws with an independent analytic calculation, check seed reproducibility, and require the conditional control to fail.

## Benchmark Numbers

N/A — no hot-path change.

## R-Parity Verdict

Parity: N/A for a new engine claim. Diagnostic evidence only: Julia B = 8000 covariances match the analytic Poisson-lognormal covariance (all |z| < 0.8). An R B = 20000 unconditional redraw from the same fitted parameters matches the analytic means (all |z| < 0.7). The stored seed-77 fixture does not. The original N4 row stays unbound; this PR does not retune that rule.

## JET / Allocs / Aqua Verdicts

- JET: not run — no `src/` change
- Allocs: not run — no `src/` change
- Aqua: not run — no package metadata change

## Checks Run

Julia 1.10.14, `OPENBLAS_NUM_THREADS=1`, targeted simulate files only (full `Pkg.test()` not run, as requested):

- `test/auto/test_issue_828_simulate_twin.jl`: 16 passed, 0 failed
- `test/test_mc_simulate_p1.jl`: 9 passed, 0 failed
- remaining targeted simulate files listed in the PR: all passed
- combined targeted tally: 240401 passed, 0 failed, 0 errored

The recorded-seed N4 twin still passes (9/9). Alternative Julia streams `Xoshiro(30_000 + k)`, k = 1:40, still fail 7 of 40 against the stored R fixture, matching the issue.

## Consistency Audit

Did not edit README, CLAUDE.md, AGENTS.md, check-log, or the original N4 test. `src/simulate_fit.jl` Poisson default path still redraws `z_total = Zmean .+ randn(rng, K)` with `Zmean = 0` when the fit has no `X_lv`.

## GitHub Issue Maintenance

refs #828. No issue comment posted.

## What Did Not Go Smoothly

gllvmTMB was not installed in this environment, so the larger R sample used the documented default path (`rnorm` scores, `exp(eta)`, `rpois`) with the Julia fitted parameters, which match the fixture log-likelihood to 4.7e-9. That is the same algorithm as `simulate.gllvmTMB_multi(..., condition_on_RE = FALSE)` for this Poisson model.

## Team Learning

A Monte-Carlo twin against one stored sample can fail many alternative seeds even when both simulators are unbiased; compare each engine with the analytic moments before changing the simulator.

## Remaining Risks

- The original N4 twin remains seed-sensitive against the seed-77 fixture. Rebinding that row needs a new pre-registration and a larger R sample.
- This PR does not add `condition_on_RE` to non-temporal Julia `simulate`.

## Known Limitations

The new test is a Julia analytic twin for the recorded Poisson fixture. It does not replace the original R-fixture N4 rule.

## Next Command

`OPENBLAS_NUM_THREADS=1 julia --project=. test/auto/test_issue_828_simulate_twin.jl`

## Rose Verdict

Rose verdict: PASS WITH NOTES — diagnosis and regression test only; original N4 row stays unbound; no tolerance change.
