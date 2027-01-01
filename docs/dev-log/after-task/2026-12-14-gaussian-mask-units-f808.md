# After Task: masked, offset and AGHQ Gaussian fits and the units of Y

## Goal

Make `fit_gaussian_gllvm` return the same fit and the same `converged` flag whatever the units of `Y`, on the routes that refit numerically (a mask, `missing` responses, an offset, or `aghq`).

## Implemented

In `src/families/aghq_gaussian_fit.jl`:

- `_gaussian_working_unit(σ, Λ)`: the power of two nearest the warm-start fit's marginal SD, `√(σ² + mean_t Σ_k Λ_tk²)`; 1 if that is not finite and positive.
- `_gaussian_rescale(θ, q, s)`: the packed parameters of `Y * s` from those of `Y` (`β` and `Λ` times `s`, `log σ` plus `log s`); returns its argument when `s == 1`.
- The masked/offset refit optimises `u -> nll(natural(u))`, so its gradient test, `x_tol` and line search act on the parameters of `Y / unit`.
- The AGHQ outer loop receives the same change of variables in its starts, adaptation callback and objective. The alternative start sets the loadings to 0.3 in working units. The stored runs, traces and starts are mapped back to the units of `Y`.
- A refit left within `100 g_tol` of the gradient test is finished with up to 10 full Newton steps (`Optim.Newton` with a static line search), accepted only if the gradient test is then met and the objective is not worse beyond rounding. The stage is recorded as `:mask_offset_newton`.
- Two docstring sentences state the rule.

## Mathematical Contract

For `s > 0`, the model for `s * Y` with offset `s * o` has the same likelihood surface in `(β/s, σ/s, Λ/s)`, and `logLik(s Y) = logLik(Y) - n_obs log s`. A power of two makes the change of variables exact in floating point. No likelihood, default or tolerance value changed. What changed is the scale on which `g_tol`, `x_tol` and the `aghq_control` gradient tolerances are applied: the units of `Y / unit` instead of the units of `Y`.

## Files Changed

- `src/families/aghq_gaussian_fit.jl`
- `test/auto/test_gaussian_mask_units_f808.jl`
- `news/gaussian-mask-units-f808.md`

## Tests Added

`test/auto/test_gaussian_mask_units_f808.jl`, one testset on fixed data (5 traits, 80 sites, rank 2, 30 % of cells masked). Four routes (zero-mean, trait intercepts, each with and without `aghq = 3`) at six scales from 2^-20 to 2^27, an offset fit at 2^27, and the two helpers. It checks the log-likelihood identity to 1e-8, `σ`, `ΛΛ'` and `β` after rescaling, and `converged`. On main 28236ce91: 67 pass, 41 fail, 6 error. On the branch: 114 of 114 pass.

## Benchmark Numbers

Same data, zero-mean masked fit, iterations of the refit on main and on the branch: scale 1: 24 and 24; scale 1024: 478 and 26; scale 2^27: 4 (stopped at the warm start) and 36.

## R-Parity Verdict

Not a parity change. gllvmTMB fits the Gaussian model through TMB and nlminb with relative tolerances; no R run was made for this fix.

## JET / Allocs / Aqua Verdicts

Aqua runs inside the full `Pkg.test` (counts in the pull request body). JET and allocation checks were not run separately.

## Checks Run

Totoro, Julia 1.12.6, `--check-bounds=yes`, private depot. The new test file was run against `origin/main` 28236ce91 (fails) and against this branch (passes). Full `Pkg.test` on Julia 1.12.6 and the touched test files on 1.13.4 are reported in the pull request body.

## Consistency Audit

Found in the second pass over `src/families/aghq_*.jl` (lane f8-08-1214, 14 Dec 2026). The closed-form Gaussian fit (no mask, no offset) already gives the same log-likelihood at scales 1, 1e3 and 1e6. The other AGHQ fitters have a log or logit link, where the units of the response enter as an additive shift of the intercept or not at all. Open issues and open pull requests were searched; none covers this (#1502 and #1517 concern the AGHQ mode check on a 2 x 3 masked matrix).

## GitHub Issue Maintenance

No issue opened or closed.

## What Did Not Go Smoothly

The first version changed only the units. The estimates then agreed across scales, but `converged` still varied: the backtracking line search stalls with a gradient of 1e-6 to 1e-5, at the optimum, because the decrease it must verify is below the rounding of the objective. On main the same stall is visible at unit scale (the trait-intercept fit of an earlier check reported `converged = false` at the optimum). The Newton finish was added for that reason.

## Team Learning

An absolute gradient tolerance is a statement about units. A fit that is equivariant in exact arithmetic still needs its stopping rule checked at two scales.

## Remaining Risks

Masked, offset and AGHQ Gaussian fits of data whose marginal SD is outside 0.71 to 1.41 now follow a different optimisation path. Their estimates agree with the old ones to optimiser tolerance where the old fit had converged, and `n_iter` differs. A fit that used to report `converged = false` because of the line-search stall can now report `true`.

## Known Limitations

`fit.optim_result` on a masked or offset fit is in working units. The AGHQ mode check tolerance (`mode_gradient_tol`, #1502) is untouched. Profile and bootstrap intervals for these fits are computed outside this file and were not examined for units.

## Next Command

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Rose Verdict

Not reviewed by Rose. Draft pull request.
