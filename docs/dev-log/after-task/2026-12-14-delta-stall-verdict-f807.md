# After Task: delta fitters do not report a stalled line search as converged

## Goal

Stop `fit_delta_gamma_gllvm` and `fit_delta_lognormal_gllvm` from returning `converged = true` at a point where the optimiser stopped on a zero step with a large gradient.

## Implemented

`src/families/twopart.jl` gains `_tp_stall_verdict(conv, res; caller)`, called after `_eta_cap_verdict` in the two delta fitters. It keeps `conv` only if `Optim.g_residual(res) <= 1e-3 * max(1, |Optim.minimum(res)|)` and warns otherwise. Nothing else in the fit changes: start values, objective, optimiser options and returned parameters are the same.

## Mathematical Contract

No model change. The added condition uses the relative gradient of `_fit_convergence` in `src/fit_verdict.jl` (max-absolute gradient over `max(1, |objective|)`), applied to the gradient Optim already holds at the last iterate, with a cut of 1e-3. It is a stall detector, not a convergence certificate: the contract's own tolerance (1e-5) and its Hessian and boundary parts are not applied here.

## Files Changed

- `src/families/twopart.jl`
- `test/test_delta_shared_predictor.jl`
- `news/delta-stall-verdict-f807.md`

## Tests Added

One testset in `test/test_delta_shared_predictor.jl` (8 assertions) on deterministic 4 × 60 data built without a random number generator: the large-unit delta-Gamma shared-predictor fit must be flagged or be near gllvmTMB's optimum (−4018.69); the same data in units of order 1 must keep `converged = true` for both families and both predictor modes, with the two shared-predictor values equal to gllvmTMB's (−394.441463, −394.185496). On main (28236ce91): 6 pass, 1 fail, 1 error. On the branch: 8 of 8 pass. The file's 38 older assertions pass unchanged.

## Benchmark Numbers

None. The check reads two numbers from the Optim result.

## R-Parity Verdict

gllvmTMB 0.9.0 on Totoro, `delta_gamma()` and `delta_lognormal()`, K = 1. 24 simulated 4 × 60 datasets (12 per family, positives multiplied by e^0, e^9, e^12, e^14, e^16, e^18). On main, 9 of the 20 large-unit Julia fits returned `converged = true` between 19 and 347000 log-likelihood units below R's optimum; on the branch all 9 return `converged = false`. The 4 unit-scale fits and the large-unit fits that agree with R to 5e-5 keep `converged = true`. Four large-unit fits that end at a different stationary point (12.9 below to 22.6 above R) also keep it.

Calibration of the cut (176 fits: 44 datasets, both families fitted to each, both predictor modes; 132 of them reported `converged = true` on main). Optim's relative gradient at the last iterate: at most 2.2e-6 for 113 fits; 1.3e-5 and 5.1e-5 for two delta-Gamma fits that stopped at the noise level of a shape near 1e7 (no downhill step left: a line probe along the gradient gains under 1e-7); at least 2.7e-2 for the 17 stalled fits. With the cut at 1e-3 the 64 unit-scale fits (all predictor and dispersion modes) have the same verdict as on main and exactly the 17 stalled fits change.

## JET / Allocs / Aqua Verdicts

Aqua runs inside the full `Pkg.test` (counts in the pull request body). JET and allocation checks were not run separately.

## Checks Run

Totoro, Julia 1.12.6, `--check-bounds=yes`, private depot. On the branch: `test_delta_fit.jl`, `test_delta_gamma.jl`, `test_delta_shared_predictor.jl`, `test_delta_disp_group.jl`, `test_delta_postfit.jl`, `test_predict_delta_shared_820.jl`, `test_second_order_delta_followup.jl`, `test_confint_bootstrap_verdict_hurdle_delta.jl`, `test_twopart_hessian_kwarg.jl`, `test_twopart_input_check.jl`, `test_twopart_substrate.jl` all exit 0, so no existing `converged` expectation moved. Full `Pkg.test` counts are in the pull request body.

## Consistency Audit

The hurdle, zero-inflated and Beta-hurdle fitters in the same files use the same `_fit_verdict(res)` and the same sentinel, so they can stall the same way. No such fit was reproduced for them, and they are not changed here. `fit_zip_gllvm`, `fit_zinb_gllvm` and `fit_zi_gllvm` already carry their own guard-stall rule.

## GitHub Issue Maintenance

No issue opened or closed.

## What Did Not Go Smoothly

The first version used the contract's 1e-5 as the cut. A cross-check over all predictor and dispersion modes then showed two ordinary fits changing verdict (relative gradient 1.3e-5 and 5.1e-5, a Gamma shape near 1e7, nothing left to gain). The cut was recalibrated on Optim's own gradient values before any counts were reported. A first control dataset built from smooth sine terms had almost no noise, so the Gamma shape ran away and the new check flagged those fits as well. They were degenerate fits, not ordinary ones; the control data now carry pseudo-random noise.

## Team Learning

A zero step is not a small gradient. Read `Optim.g_residual` before trusting `Optim.converged` on any objective that can return a sentinel.

## Remaining Risks

A fit that used to be reported converged with a relative gradient above 1e-3 is now reported not converged. None of the package's delta tests contains such a fit, and none of the 115 non-stalled fits in the calibration set comes within a factor of 19 of the cut.

## Known Limitations

This changes the verdict, not the cause. The stall comes from site mode searches that fail when a Newton step's gain is below the rounding of the site log-posterior (`_twopart_mode_stage`, the subject of draft #1686, which does not yet cover values of this size), and from the shared-predictor start value `0.5 * (βz0 + βc0)`, which is far from the optimum when the positives are large. Both are recorded in the lane's RESULT.md and DECISIONS.md.

## Next Command

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Rose Verdict

Not reviewed by Rose. Draft pull request.
