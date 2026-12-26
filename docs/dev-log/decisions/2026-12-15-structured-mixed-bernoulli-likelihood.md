# Bernoulli logit in the structured mixed likelihood

| Conditional quantity | Bernoulli logit with one trial |
|---|---|
| Mean | `p = 1 / (1 + exp(-η))` |
| Log density | `yη - log(1 + exp(η))` |
| Score in `η` | `y - p` |
| Negative observed curvature | `p(1 - p)` |
| Curvature derivative in `η` | `p(1 - p)(1 - 2p)` |

The Bernoulli log density uses the same latent predictor as the other trait
families. One binary response contributes one trial. Its link and variance
function are fixed, so it adds no dispersion coordinate. The mixed rank
objective conditions exactly on the observed Gaussian cells before finding
the joint mode of the Poisson, Exponential and Bernoulli likelihoods.
The final Laplace score uses the normalized densities and the joint mode
determinant. It uses the derivative of the observed curvature in the outer
gradient.

When the expected improvement is smaller than floating-point resolution,
the mode solver can accept a final Newton step after recomputing and
checking the original stationarity tolerance. This keeps numerical
roundoff in a line search from rejecting a valid likelihood point.

The selector validates the measured Bernoulli cells at entry and validates
each training split before fitting. Both binary outcomes must occur in
each observed Bernoulli trait. The held score subtracts the training
Laplace log likelihood from the joint log likelihood at the fitted
training parameters. `Bernoulli()` identifies binary traits when Gaussian,
Poisson and Exponential traits are present. Use the single-family
`Binomial()` route for grouped trials.

The production implementation extends the mixed rank source at
`fc495a3929b63325d220581641bf0a28a7330674`. It uses the existing Julia
logit inverse and the same model as the independently reviewed G26a
R, Python and Julia fixed-parameter calculations.
