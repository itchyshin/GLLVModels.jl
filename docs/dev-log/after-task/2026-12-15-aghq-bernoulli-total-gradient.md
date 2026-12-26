# Total gradient for rank-two Bernoulli AGHQ

## Scope

This change addresses #1952 for complete rank-two Bernoulli-logit panels at four or more nodes per latent dimension with the default outer controls. Each start may use the direct optimizer. If it encounters clipped probabilities, repaired curvature or a result that fails certification, it can return to the existing frozen-node optimizer. Grouped trials, masked responses, other links and custom outer schedules use that existing route.

## Numerical contract and provenance

The derivation follows the rank-two gllvmTMB evaluator in `R/aghq-binary.R` at `8da769e1f02e6e5b51f507c4acf8cee20dff28d3`. The Julia implementation uses its own likelihood, grid and mode solver. The candidate value includes the normal prior, the existing quadrature weights and the inverse-Cholesky Jacobian.

The derivative includes the motion of both the mode and the inverse-Cholesky node transform. For the mode equation `g(m, theta) = 0`, the solver uses `dm/dtheta = -H^-1 g_theta` through a two-dimensional adjoint solve. The fit evaluates the candidate at fresh modes, compares its likelihood with the existing Julia evaluator and checks its total gradient. Fit metadata identifies the derivative used for convergence. Confidence intervals use the existing frozen objective.

## Validation

The focused binomial, outer-optimizer and public-fit tests exercise central differences of the re-adapted likelihood, large loadings, sparse presences, and the extreme-logit fallback. The synthetic fit benchmark compares 120 sites and six responses at four, five and eleven nodes and uses a reduced model with the first response intercept pinned to zero. The public fit route is exercised separately.

Times are medians of three runs after warm-up on Julia 1.13.4 with one BLAS thread. Both methods used the same starting parameters and node count for each pair.

| Nodes per dimension | Frozen-node pair (s) | Total-gradient pair (s) | Frozen LRT | Total-gradient LRT |
|---:|---:|---:|---:|---:|
| 4 | 1.236 | 0.322 | 8.752397 | 8.711886 |
| 5 | 2.477 | 0.309 | 8.692626 | 8.692612 |
| 11 | 9.555 | 0.831 | 8.691154 | 8.690936 |

The frozen-node runs did not converge on this fixture. The new runs all converged. Re-adapted finite differences independently confirmed stationarity within `1e-4` in every free coordinate. The corrected likelihood was lower on the negative log scale for all six fits. The largest LRT discrepancy occurred at four nodes, where the frozen solver stopped furthest from stationarity.

## Review boundary

The new function and derivative are internal. The exported fitter has no new arguments. Its docstring explains the convergence rule and the scope of the fast path. The likelihood, node defaults, and uncertainty estimators retain their previous definitions. The benchmark measures one fixture. Full-suite and platform checks remain review gates for this draft.
