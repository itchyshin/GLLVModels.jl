## 1. Goal

Compare two source ranks for traits with Gaussian and Poisson responses.

## 2. Implemented

The named selector accepts a family marker for each trait and estimates
one shared Gaussian residual SD. Each rank fit records information
criteria and convergence diagnostics.

## 3a. Decisions and Rejected Alternatives

Solve the count mode after conditioning on the Gaussian observations.
Evaluate the original joint likelihood at the reconstructed mode with its
observed Hessian. The derivative and score still target the joint model.

## 4. Files Touched

The code changes cover the mixed mode, the structured fitter and selector,
the rank-selection tutorial and the mixed tests. The
[conditioning note](../decisions/2026-12-14-mixed-rank-conditioning.md)
records the derivation and reference.

## 5. Checks Run

`310fcb674` passed 330 focused assertions, including 31 mixed checks. All
six 400-cell fits qualified. Cell BIC selected (0,2), and AIC and group
BIC selected (1,1).

## 6. Tests of the Tests

The tests check finite-difference gradients and a singular case with a
known marginal likelihood. The alias guard rejects the common latent
counterexample and admits its common independent counterpart.

## 7a. Issue Ledger

The [check log](../check-log.md) records the exact package revision.

## 8. Consistency Audit

Astra 6.3 High checked the mode calculation, derivatives, fixed points
and residual alias case. All six fixed native likelihoods agree within
`5.35e-12` and the three criterion minima match R on the fixture.

## 9. What Did Not Go Smoothly

The previous mixed grid qualified four candidates. The conditional mode
qualified the other two at the same outer gradient cutoff. A separate
test exposed a Gaussian residual alias when a common uniqueness traded
variance with latent loadings.

## 10. Known Residuals

The independently optimized grids differ by up to about 2.317
log-likelihood units. The optimizer checks differ by package.

## 11. Team Learning

Exact Gaussian conditioning improves the numerical mode without changing
the observed Hessian used to score the model.

## 12. Cross-Product Coverage

The comparison covers complete replicated Gaussian and Poisson traits
with two fixed covariance sources. It does NOT cover mixed response
masks, mixed prediction, other likelihoods or rank recovery.
