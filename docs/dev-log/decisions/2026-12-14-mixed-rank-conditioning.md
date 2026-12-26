# Conditioning the mixed Gaussian and Poisson rank fit

The model has one estimated observation SD for Gaussian trait rows and a
unit-dispersion Poisson log-link likelihood for count rows. Trait covariance
from each source enters both response components. The gllvmTMB rank grid
uses these families and a common Gaussian SD on the replicated fixture.

Write the latent contribution as `L*z`, where `z` is standard Gaussian,
and split the rows of `L` into Gaussian and count blocks. Let `B` be the
Gaussian rows of `L` divided by the observation SD. Conditional on the
Gaussian observations, the latent precision is `Q = I + B'B` and its mean
is `m = Q \ (B' * residual / sd)`. If `U` is the upper Cholesky factor of
`Q`, then `z = m + U \ u` gives a standard Gaussian prior for `u` under
that conditioning. The count likelihood can use the ordinary Poisson mode
solver with loading `L_count / U` and offset `X_count*beta + L_count*m`.

The implementation maps the mode back to `z`, checks the joint score and
uses the full joint observed Hessian for the Laplace term. The parameter
gradient still differentiates that same joint likelihood. Conditioning
changes the coordinates of the mode solve and leaves its statistical target
unchanged. The reference grid compares the calculation at six saved native
R parameter points. The focused tests also check a singular latent covariance
for which the marginal likelihood follows directly from the Gaussian and
Poisson terms.

The residual alias check includes latent sources with a common diagonal.
For two traits at one observation per unit, changing the loadings and
the common diagonal can offset a change in Gaussian residual variance
while preserving the joint response covariance. An independent source
with only a common diagonal cannot make that exchange by itself.

In blocked selection, the training fit uses all responses from training
groups only. The Gaussian residual SD and both source covariances stay
fixed when computing the joint likelihood of the training and held
responses. The training and joint likelihoods have their own conditional
modes. Their difference approximates the joint log density of the full
held block. The fixed-point check compares this calculation to Gaussian
conditioning followed by independent quadrature for the Poisson terms.
