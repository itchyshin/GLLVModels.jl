# After task: unit-tier Gaussian fitter, zero unique SDs, units and ranks

Date: 2026-12-22. Refs #2066 and #1649.

## What changed

`fit_latent_unique_unit_gaussian` only. The likelihood is not edited.

- A unique SD estimated at zero is a boundary. The fit warns, names the traits and returns `converged = false`. That `log(d_B)` has a `NaN` standard error. The other standard errors are finite and hold the SD at zero.
- The test for zero uses the likelihood: setting the SD to zero fits as well as the value where the optimiser stopped, to 1e-8. Before, the sign of a Hessian eigenvalue near 1e-14 decided the verdict.
- The gradient in `log(d_B)` also vanishes at zero when a positive SD fits better. The fitter now checks for that and restarts from the better point.
- `X` is centred and scaled by column. `Y` is replaced by its least-squares residuals on `X` and divided by one common scale. Estimates, covariance and logLik are mapped back.
- The rank of `X` is checked on its centred, scaled columns, so it does not depend on their units. The tolerance allows for rounding error. Before, four dummy columns that sum to one passed as full rank at 1000 to 3000 observations.
- A rank with `(p - K)^2 < p + K` throws an `ArgumentError`, by the rule that `fit_gaussian_pervar_gllvm` uses.
- The K = 2 recovery data come from `StableRNG`. With `MersenneTwister` they differed by Julia version, and on 1.10 the third unique SD was estimated at zero.
- The refusal tests use three traits, so each call meets its own check and not the rank bound.

No public name is added beyond the three in PR 2066.

## Evidence

Linux x86_64, Julia 1.13.1 and 1.10.12, one thread.

- Tests on both versions, with and without `--check-bounds=yes`: 75 recovery and refusal checks, 154 R parity checks (gllvmTMB 0.8.0), 112 checks in the new boundary file. All passed.
- The new file on the code before this change: 61 checks fail on 1.13.1 and 60 on 1.10.12. On both, one more call stops with an error, so 105 of the 112 checks are reached.
- Eighteen planted faults each make a test fail (one of them was run under `--check-bounds=yes`, where it matters). One of them forces `converged = true` (9 failures).
- 300 simulated data sets, old code against new. 150 are interior fits and converge in both; logLik differs by at most 1.0e-10 and the residual SD by 1.1e-8. The other 150 have a unique SD at zero. The old code called 143 of them converged.
- Adding b x to `Y`, for b from 10 to 1e6, only moves the slope: converged in at most 48 iterations, logLik within 2e-8.
- Rank check on 12 kinds of deficient `X` and 9 kinds of full-rank `X`, up to 1e6 rows: the smallest singular value is about 25 times below the tolerance or lower for the first, and 3e5 times above it or higher for the second.
- Scorecard data `gauss_rep` in 20 row and trait orders: `converged = false` in all 20, with se(b1) = 0.0930455 each time. Before, 19 of 20 said converged.

## Limits

- gllvmTMB reports convergence code 0 on `gauss_rep`. The Julia package calls the same optimum a boundary and does not report it as converged. The two flags differ there by design.
- In one of the 300 data sets, a boundary fit (already reported as not converged) was 0.0045 logLik units below a better local maximum.
- The optimiser runs from one start. In a review sweep of 240 designs (p from 3 to 6, K up to 3), 8 of 146 fits with a unique SD at zero ended 0.10 to 1.05 logLik units below a better maximum. No converged fit did.
- The full suite and the scorecard were not run.
