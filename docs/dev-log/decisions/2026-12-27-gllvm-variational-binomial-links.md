# Wide grouped binomial variational links and the JJ bound

The ordinary wide variational fit uses the existing integer
success and trial-count representation. A zero-trial cell is
unmeasured, so also keeps its position under the include policy.
The default family link is logit and the default variational
evaluator is seven-node Gauss–Hermite. The explicit JJ bound
requires that same logit family link.

For the probit expectation, each node contributes
`y * log Φ(η) + (n-y) * log Φ(-η)` plus the log binomial
coefficient. At projected variance up to `1e-6`, use the value at
the projected mean plus half that variance times the second
derivative. The normal inverse Mills ratio and its derivatives
use a continued fraction in the far left tail.

For the complementary log-log link, integrate the failure term
exactly as `-(n-y) * exp(m + v/2)`. Evaluate the success
contribution with Gauss–Hermite nodes, using the pinned
`1e-300` guard for very negative log rates.

For the logit JJ bound, write `x = sqrt(m²+v)/2`. The expected
softplus upper bound is `log(2*cosh(x)) + m/2` with the
pinned small-`x²` polynomial. The reported lower bound is
`ELBO_JJ`, and the public score interface supplies point
estimates. GH returns the conditional SD when the existing
variability guard passes.

Reference: `fam == 1` in `inst/tmb/gllvmTMB_va_r3.cpp`,
public evaluator choices in `R/gllvmTMB.R`, and the posterior
SD restriction in `R/va-methods.R` at gllvmTMB
`217a2e6b3408e050da44018af4387ef4a8a3dc96`.
