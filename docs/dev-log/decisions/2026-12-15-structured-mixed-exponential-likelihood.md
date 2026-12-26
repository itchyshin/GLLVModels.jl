# Structured Gaussian, Poisson and Exponential rank likelihood

The structured selector maps each trait row to a family. The supported
compositions have Gaussian and Poisson traits, with optional Exponential
traits. The kernel projection and covariance rank parameters are shared
across the trait rows. Gaussian observations contribute one shared residual
variance. Poisson and Exponential observations have no dispersion parameter.

| Family | Conditional log density at predictor `η` | Score in `η` | Negative curvature | Curvature derivative |
|---|---|---|---|---|
| Gaussian identity, residual SD `σ` | `-log(2πσ²)/2 - (y-η)²/(2σ²)` | `(y-η)/σ²` | `1/σ²` | `0` |
| Poisson log | `yη - exp(η) - log(y!)` | `y - exp(η)` | `exp(η)` | `exp(η)` |
| Exponential log | `-η - y exp(-η)` | `y exp(-η) - 1` | `y exp(-η)` | `-y exp(-η)` |

The Julia implementation conditions the whitened latent vector exactly on
the measured Gaussian cells. It solves for the mode of the remaining
Poisson and Exponential terms in standardized Gaussian coordinates.
The final score uses the normalized observation densities and the joint
mode determinant with observed curvature. For a held block, evaluate the
joint and training Laplace log likelihoods at the same training fit and
subtract. Every likelihood and observation count excludes masked cells.

The formulas were derived from the three response laws. The production
route builds on the existing Julia mixed-rank implementation at
`343b91f9baf16a2669a09b428cffc3630dccfc9f`. The fixed-point gate compared
the Julia component densities and composition to direct joint R
integration by Laplace approximation and a separate Python Gaussian
conditioning implementation on the same 16 parameter vectors.
