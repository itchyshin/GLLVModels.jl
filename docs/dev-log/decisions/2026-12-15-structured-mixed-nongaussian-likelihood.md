# Structured response mixtures without Gaussian traits

The existing mixed rank selector maps each trait row to its observation
law. A mixture can use at least two of Normal, Poisson, Exponential and
Bernoulli. Gaussian traits share one fitted residual SD. When there are
no Gaussian traits, the likelihood uses only the group-level latent
covariance sources and has no Gaussian residual coordinate.

| Conditional law | Log density | Score in the predictor | Negative observed curvature |
|---|---|---|---|
| Poisson log | `yη - exp(η) - log(y!)` | `y - exp(η)` | `exp(η)` |
| Exponential log | `-η - y exp(-η)` | `y exp(-η) - 1` | `y exp(-η)` |
| Bernoulli logit | `yη - log(1 + exp(η))` | `y - p` | `p(1 - p)` |

Here `p` is the inverse logit of `η`. The score evaluates the joint mode
in the whitened source coordinates. Without Gaussian traits there is
no Gaussian conditioning step. The observed-curvature Laplace
determinant and its derivatives remain part of the fit. The mean and
source coordinates are optimized with zero dispersion coordinates.

The audited five-trait two-source fixture has 15 parameters at ranks
`(0,0)`; ranks `(0,1)`, `(0,2)`, `(1,1)` and `(1,2)` use 20, 24,
25 and 29 parameters. Bernoulli uses one implicit trial, and each
training trait needs both observed outcomes. The blocked score uses
the joint and training likelihoods at the training fit with the
measured-cell mask.

The implementation extends `d4244ad5f0457e4cce4cbe7e17ea9c542c9676c7`
using the common-coordinate G28a receipts in coevolution `4ba85b78`.
