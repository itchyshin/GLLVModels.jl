# After Task: AGHQ conditional-mode check at high site curvature

## Goal

Stop the AGHQ adapters from rejecting an exact conditional mode because its gradient cannot be made smaller than rounding allows.

## Implemented

- `src/families/aghq_grid.jl`: `_aghq_mode_step_negligible(logjoint, z)`. It forms the gradient and the observed precision `H` at `z` and returns `true` when `H` is positive definite and `max|H \ ∇| <= 1e-12 * max(1, max|z|)`.
- `src/families/aghq_poisson.jl`, `aghq_binomial.jl`, `aghq_nb2.jl`, `aghq_tweedie.jl`, `aghq_delta_gamma.jl`: the mode is accepted if `g <= mode_gradient_tol` (as before) or if that helper returns `true`. The helper is evaluated only when the first test fails.

## Mathematical Contract

The quadrature needs the mode to be located, that is, the distance to the stationary point must be negligible in units of the latent variable. `max|∇| <= tol` implies that only when the curvature is moderate; the distance is `H \ ∇`. At a site with curvature `c` the gradient evaluated in Float64 has rounding error of order `eps * c * |z|`, so for `c` above about 1e8 the absolute test at 1e-7 is not attainable at any `z`. The new certificate bounds the Newton step directly. No likelihood, default or public keyword changed.

## Files Changed

- `src/families/aghq_grid.jl`
- `src/families/aghq_poisson.jl`
- `src/families/aghq_binomial.jl`
- `src/families/aghq_nb2.jl`
- `src/families/aghq_tweedie.jl`
- `src/families/aghq_delta_gamma.jl`
- `test/auto/test_aghq_mode_high_curvature_f808.jl`
- `news/aghq-mode-high-curvature-f808.md`

## Tests Added

`test/auto/test_aghq_mode_high_curvature_f808.jl`. Poisson data built from fixed latent values with log-exposure offsets 15, 18 and 20 (counts up to 1e7, 1e9 and 1e10): adaptation at the Laplace optimum returns one finite cache per site, the first AGHQ run is usable, and the fit agrees with the Laplace fit to 0.5 in log-likelihood. The helper is checked on a steep quadratic (accepts the exact mode and a 1e-14 displacement, refuses a 1e-9 displacement, a non-finite point and a minimum). A mode search cut to one iteration is still refused. On main 28236ce91: 7 pass, 7 error. On the branch: 24 of 24 pass.

## Benchmark Numbers

None. The extra Hessian is formed only at a site whose gradient test fails.

## R-Parity Verdict

On the offset-15 data gllvmTMB 0.9.0 (`aghq = 5`, `aghq_ridge = Inf`) enters quadrature, stalls at the warm start and reports logLik -2749.6887. Julia main returned -410024.458 as an AGHQ fit. This branch returns -2749.689, not converged (`:adaptation_cap`). Neither engine certifies convergence on these data.

## JET / Allocs / Aqua Verdicts

Aqua runs inside the full `Pkg.test` (counts in the pull request body). JET and allocation checks were not run separately.

## Checks Run

Totoro, Julia 1.12.6, `--check-bounds=yes`, private depot. The new test file was run against `origin/main` 28236ce91 (errors) and against this branch (passes). Full `Pkg.test` on Julia 1.12.6 and the touched test files on 1.13.4 are reported in the pull request body.

## Consistency Audit

Found in the second pass over `src/families/aghq_*.jl` (lane f8-08-1214, 14 Dec 2026). The same check exists in seven adapters. Five are changed. The Gaussian adapter is left to #1502 and #1517, which address its mode check. The ordinal adapter is left to #1380 and #1098; its curvature is bounded by the loadings, so the rounding stall needs loadings of about 1e4. The existing test that a one-iteration mode search fails (`test/test_aghq_poisson.jl`) is unaffected.

## GitHub Issue Maintenance

No issue opened or closed.

## What Did Not Go Smoothly

A binomial case with 1e9 trials per cell still fails: its mode search stops about 1e-8 from the mode (gradient 2.5), which is a real miss, and the BFGS refinement in that adapter cannot resolve the objective at that size. It is listed under Known Limitations and was removed from the test.

## Team Learning

A stationarity test on the gradient alone is a statement about curvature as well. Where the curvature can grow with the data, bound the Newton step.

## Remaining Risks

A site whose gradient lies above `mode_gradient_tol` and whose Newton step is below 1e-12 is now accepted where it used to be an error. That is the intended change; `integration.mode_gradient_max` can therefore exceed `mode_gradient_tol` on such fits.

## Known Limitations

Binomial cells with about 1e9 trials: see above. The policy that returns a moved but failed second-start point as the AGHQ fit (Q-F8-2 in the lane decisions) is unchanged; this fix removes one way of reaching it. AGHQ fits of counts near 1e7 and above end with `converged = false` in both engines.

## Next Command

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Rose Verdict

Not reviewed by Rose. Draft pull request.
