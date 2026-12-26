# After Task: Low-rank Bernoulli AGHQ adaptation speed (refs #1952)

## Goal

Reduce the cost of each fresh low-rank Bernoulli AGHQ adaptation while keeping the same log-likelihood, modes, observed curvature, and fitted parameters.

## Implemented

On the Float64 logit path, `aghq_binomial_problem` now starts each site Newton solve from the previous accepted mode, falls back to a cold solve when the warm proposal fails the existing mode check, and replaces repeated ForwardDiff gradient/Hessian evaluations at the mode with analytic clamped-logit derivatives. Probit and cloglog keep the previous cold ForwardDiff adaptation. The frozen-node objective and the rank-two total-gradient fit path are unchanged.

## Mathematical Contract

The joint remains the frozen binomial kernel plus the standard-normal prior. Interior logit cells contribute score `y(1-μ) - (n-y)μ` and weight `n μ (1-μ)`. Clamp boundaries contribute zero score and curvature, matching `_aghq_binomial_logpdf`.

## Files Changed

- `src/families/aghq_binomial.jl`
- `test/auto/test_issue_1952_bernoulli_aghq_speed.jl`
- `docs/dev-log/after-task/2026-12-25-issue-1952-bernoulli-aghq-speed.md`

## Tests Added

`test/auto/test_issue_1952_bernoulli_aghq_speed.jl` (175 assertions): pinned caches and fit, analytic vs ForwardDiff, warm vs fresh cold re-adaptation, masks/offsets/trials, sparse and unequal loadings, probit path unchanged.

## Benchmark Numbers

Linux x86_64, Julia 1.10.14, `OPENBLAS_NUM_THREADS=1`. Synthetic Bernoulli panel, 150 sites, 9 responses, K=2.

| Quantity | origin/main | this branch |
|---|---:|---:|
| adapt allocations | 2,142,176 bytes | 774,192 bytes |
| 20 nearby adapt calls | 0.1802 s | 0.1479 s |
| warmed k=5 fit | 0.859 s | 0.693 s |
| warmed fit loglik | -848.871120356364 | -848.871120356364 |

Issue fixture nll values at k=4,5,11,17 matched main to 12 decimals. Adapt median on that fixture fell from about 0.004–0.005 s to 0.0012 s.

## R-Parity Verdict

Parity: N/A — no live R re-run in this slice. Julia log-likelihood and fit pins match the pre-change adapter on the recorded fixtures.

## JET / Allocs / Aqua Verdicts

- JET: not run — targeted AGHQ tests only
- Allocs: adapt allocations fell from 2,142,176 to 774,192 bytes on the 150×9 panel
- Aqua: not run — no export or Project.toml change

## Checks Run

```
OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no -e 'using Test; include("test/test_aghq_binomial.jl"); include("test/test_aghq_public_binomial.jl"); include("test/auto/test_aghq_binomial_simulate_masked_trials_f808.jl"); include("test/auto/test_aghq_fit_keeps_offset_f808.jl"); include("test/auto/test_issue_1952_bernoulli_aghq_speed.jl")'
```

- `test_aghq_binomial.jl`: 78 + 10 passed
- `test_aghq_public_binomial.jl`: 108 + 5 passed
- `test_aghq_binomial_simulate_masked_trials_f808.jl`: 11 passed
- `test_aghq_fit_keeps_offset_f808.jl`: 15 passed
- `test_issue_1952_bernoulli_aghq_speed.jl`: 175 passed

Full `Pkg.test()` was not run.

## Consistency Audit

No README, public API, or capability-matrix change.

## GitHub Issue Maintenance

refs #1952. Issue remains open: high-order error-versus-time comparison and a live R companion timing were not part of this slice.

## What Did Not Go Smoothly

A near-saturated unclamped point (`|z|≈18`) differed from ForwardDiff by about 1e-7 because ForwardDiff through `log(p)` / `log1p(-p)` is noisy there. Adaptation is evaluated at the mode, and the saturated clamp branch matches ForwardDiff.

## Team Learning

Warm-start timings must be compiled before measurement; the first warm call is otherwise dominated by compilation.

## Remaining Risks

- Shared previous-mode state is per problem object and assumes single-threaded adaptation.
- Fit-level speedup is smaller than adapter speedup because the frozen node loop is unchanged.

## Known Limitations

Probit and cloglog still use cold ForwardDiff adaptation. Custom outer schedules and grouped/masked public fits keep their existing routes.

## Next Command

`OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no -e 'using Test; include("test/auto/test_issue_1952_bernoulli_aghq_speed.jl")'`

## Rose Verdict

Rose verdict: PASS WITH NOTES — targeted tests and likelihood pins hold; full suite, JET, and live R timing were not run.
