# After Task: Ordinal log-scale likelihood (G03 obs-lik-extra-F1)

## Goal

Replace the per-trait ordinal probability floor of `1e-12` with the gllvmTMB log-scale CDF kernel, and take the score and curvature from that same kernel.

## Implemented

Logit and probit category probabilities are now `log F` and `log(F(upper) − F(lower))`, floored at `log(1e-300)` (`-690.7755278982137`), matching gllvmTMB's obs-loglik tail policy (fid 14 and 20). Probit uses `log(Φ(x))` for `x ≥ -20` and the Mills expansion below. The Laplace score and weight are `ForwardDiff` derivatives of that floored kernel, so a tail contribution is not replaced by the constant `log(1e-12)`. `log(exp(a)+exp(b))` uses TMB's value branch rather than `max`/`abs`; at a tie the branch has the derivative of the smooth sum, which the `max`/`abs` form does not (a logit half-probability score came out as `-1.5` instead of `-0.5` and the mode search stalled). The AGHQ joint, the phylogenetic ordinal log-posterior, and the two dense test oracles call the same kernel.

## Mathematical Contract

For category `c`, cutpoints `τ`, and linear predictor `η`,

- bottom: `ℓ = log F(τ_c − η)`
- top: `ℓ = log F(η − τ_{c−1})`
- interior: `ℓ = log(F(τ_c − η) − F(τ_{c−1} − η))`

with `F` the logistic CDF (logit) or `Φ` (probit), then `ℓ ← max(ℓ, log(1e-300))`. Score `∂ℓ/∂η` and weight `max(−∂²ℓ/∂η², 0)` are derivatives of this floored map. Reference: gllvmTMB `gll_log_inv_logit`, `gll_log_inv_logit_diff`, `gll_log_pnorm`, `gll_log_pnorm_diff`, and the `CondExpLt` floor at `log(1e-300)` (Kristensen et al. 2016 for the CppAD conditional).

## Files Changed

- `src/families/ordinal.jl` — log-CDF kernel, floor, score/weight.
- `src/families/aghq_ordinal.jl` — joint uses `_ord_logprob`.
- `src/phylo_ordinal_xlv.jl` — phylogenetic log-posterior uses `_ord_logprob`.
- `test/auto/test_ordinal_logscale_tail.jl` — tail regression.
- `test/test_phylo_ordinal_xlv.jl` — dense oracle uses `_ord_logprob`.
- `test/test_convergence_sweep.jl` — #574 log-posterior is the mode-search objective.
- `test/test_confint_bootstrap_verdict_ordinal.jl` — comment only; the `1e-12` claim was false.
- `docs/dev-log/check-log.md` — this run's tally.

## Tests Added

`test/auto/test_ordinal_logscale_tail.jl`, 64 assertions. They failed on main (34 passed, 25 failed, 1 errored: `_ord_logprob` was undefined in the floor testset) and pass after the change. The probit category-1, cutpoint-0, `η = 10` case checks the site loglik against `logcdf(Normal(), -10)` (`-53.23128515051248`), not `log(1e-12)`. Interior, top, and middle cells check the log probability, the score, and the curvature against finite differences of the same site loglik.

## Benchmark Numbers

N/A — no timed hot-path benchmark. The mode finder now differentiates the scalar kernel with ForwardDiff on every trait and iteration. The ordinal file set grew from 3m40s (19 files, old kernel) to 5m38s (those files plus the convergence sweep and the new tail file, new kernel) on this VM, which is not a like-for-like timing.

## R-Parity Verdict

Parity: the kernel matches the gllvmTMB log-scale formulas and the `log(1e-300)` floor. The live RCall file `test/parity/test_ordinal_probit_parity.jl` was not run (no R / gllvmTMB in this environment). Within `|η| ≤ 30` the floor does not bind: `log Φ(-30) ≈ -454`.

## JET / Allocs / Aqua Verdicts

- JET: not run.
- Allocs: not run.
- Aqua: not run. No `Project.toml`, export, or dependency change.

## Checks Run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1 \
  julia --project=. --startup-file=no
```

Julia 1.10.10.

- Main source, 19 ordinal files: 522 passed, 0 failed, 1 broken, total 523, 3m40s.
- New tail file on main source: 34 passed, 25 failed, 1 errored, total 60.
- After the kernel, before the `logspace_add` branch: 605 passed, 0 failed, 1 errored, 1 broken. The error was LogitLink AGHQ, site 1, `gradient_max=0.30617295559737806`.
- After the branch form, 19 ordinal files + `test/test_convergence_sweep.jl` + the tail file: 607 passed, 0 failed, 1 broken, total 608, 5m37.9s.

The broken test is the skipped R paired cell in `test/test_second_order_ordinal_pertrait_ci.jl` (`GLLVM_PARITY_TESTS` unset). Full `Pkg.test()` was not run.

## Consistency Audit

Searched `1e-12` under `src/` and `docs/` and the ordinal likelihood comments. The remaining `1e-12` in `src/families/ordinal.jl` is the #574 line-search slack (`q1 >= q0 - 1e-12`), not a probability floor. No README or `docs/src` page stated the old floor. `CLAUDE.md` and `AGENTS.md` were not edited.

## GitHub Issue Maintenance

No issue action. The request was a draft pull request, with no review request and no mention.

## What Did Not Go Smoothly

`max`/`abs` in `logspace_add` is the right value and the wrong derivative at a tie. ForwardDiff reported a logit score of `-1.5` at `η = 0` (true value `-0.5`). The damped Newton step went uphill, shrank below `1e-9`, and stopped, so the AGHQ joint gradient stayed at `0.306`. The value-branch form fixes the tie.

## Team Learning

A log-sum-exp written with `abs` needs a derivative check at the tie, not only a value check in the tail.

## Remaining Risks

- Full `Pkg.test()`, JET, and Aqua were not run.
- The live gllvmTMB ordinal parity cell was not run.
- `_clamp_eta` still clamps the linear predictor to `[-30, 30]` before the kernel. The joint gradient differentiates through that clamp; the mode finder differentiates the kernel at the clamped value. Past the clamp those two disagree. The new floor is not what binds there.

## Known Limitations

Predict, simulate, and the probability-scale `_ord_prob` are unchanged. The `η` clamp is unchanged. This does not add a response family or change a public signature.

## Next Command

`julia --project=. -e 'using Pkg; Pkg.test()'` on a machine that can spare the full suite, then the opt-in ordinal RCall file with `GLLVM_PARITY_TESTS=1`.

## Rose verdict

Rose verdict: PASS WITH NOTES — ordinal file set is green and the tail regression fails on main, but the full suite, JET, Aqua, and the live R cell were not run, and the η clamp is still outside the new kernel.
