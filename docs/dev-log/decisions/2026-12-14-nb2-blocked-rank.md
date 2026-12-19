# Joint held-block scoring for NB2

The NB2 blocked rank selector estimates rank-specific covariance, regression
coefficients and one NB2 size per trait from training groups. At those parameters
it evaluates the joint log likelihood of training and held cells and subtracts
the training log likelihood. Both terms use a Laplace approximation with the
observed conditional Hessian in independent Gaussian latent coordinates.

The count derivatives reuse the existing Julia NB2 mean and size convention.
For mean μ, count y and size r, the conditional log likelihood has score
`(y - μ) / (1 + μ/r)` with respect to `log(μ)` and negative second derivative
`r * μ * (y + r) / (r + μ)^2`. The latent Gaussian adds identity precision.
Newton solves this conditional mode, with step halving on the joint density.
The existing roundoff-only covariance factorization admits singular kernels
on their supported span. The original NB2 information-criterion path retains
its existing mode routine.

The score follows the joint predictive target checked against the gllvmTMB
implementation and the independent dense and quadrature calculations in the
shared rank-selection fixture. The approximation conditions on training
estimates and keeps each measurement group in a single fold.
