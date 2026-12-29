# Phylogenetic missing predictors in the ordinary Gaussian formula

The predictor belongs to the response tip, and each unit repeats the
same predictor value for that tip. The long front end checks that
mapping before converting the outcome grid to the native matrix
likelihood. It selects tip covariance from the existing root-dropped
precision by label. The Julia posterior report uses the tree tip order.

The fit uses the existing nugget likelihood in
`src/missing_predictor_phylo.jl`. It estimates a shared outcome
intercept and slope, latent loadings on the response axis, and a
Gaussian predictor with phylogenetic covariance plus residual
variance. These are the coordinates used by the pinned
`R/missing-predictor.R` and `R/fit-multi.R` route at
`217a2e6b3408e050da44018af4387ef4a8a3dc96`.

The posterior uncertainty calculation uses the precision of the
missing predictor conditional on observed predictors and outcomes.
Let `C` be that conditional covariance, `J` the derivative of its
conditional mean with respect to the fitted parameters, and `H` the
Hessian of the marginal negative log likelihood. The reported
variance is the diagonal of `C + J H⁻¹ Jᵀ`. The information
calculation uses a lower-triangular leading loading block to remove
redundant rotations without changing the response covariance. A
factorization failure reports unavailable uncertainty.

The initial R–Julia fit evidence covers an unweighted complete
Gaussian response grid, one missing predictor, one tree keyed to
the response column, shared outcome effects and one or two latent axes
with `unique = false`. The estimate and standard error are compared
independently. This check does not establish interval calibration.
