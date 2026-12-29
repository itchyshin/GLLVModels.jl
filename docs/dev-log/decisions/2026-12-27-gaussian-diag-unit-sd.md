# Gaussian unit-diagonal random-effect standard deviations

For observation residual variance e, unique variances ψ, and loading
matrix L, a complete intercept-only Gaussian unit has marginal covariance
C = LL′ + diag(ψ + e). Let A = diag(ψ) and r be the centred response
vector. The conditional mean of the independent unit effects is AC⁻¹r.

For a retained long fit, r is the residual after applying its fitted
design to all fixed coefficients, including any common covariate
slopes. The same fitted design defines both the marginal likelihood
and the derivative of the conditional mean. Response and unit labels
follow the long formula's sorted grid.

The covariance of the estimated conditional mean uses the derivative of
AC⁻¹r against the fixed-parameter covariance. The fixed coordinates are
the intercepts, packed loadings and log unique SDs. Julia computes the
derivative with ForwardDiff and solves against a Cholesky factor of the
marginal information. It uses central score differences with step 0.001,
matching the pinned TMB sdreport convention when latent effects remain
on the tape.
The fitter and its objective are unchanged.

The remaining variance is the sum of two terms. Set V = diag(ψ + e),
w = ψ / (ψ + e) elementwise, and M = I + L′V⁻¹L. The retained latent
scores contribute w² multiplied by the diagonal of LM⁻¹L′. Cell
variance contributes w times e. Computing the sum directly avoids
subtracting covariance matrices when e is small.

Provenance: gllvmTMB `217a2e6b3408e050da44018af4387ef4a8a3dc96`,
`R/re-uncertainty.R` and `src/gllvmTMB.cpp` (`s_B_conditional_mean` and
`s_B_conditional_variance`). The pinned R adapter sums the reported
conditional cell variance and the squared ADREPORT standard error.
The Julia implementation uses the closed-form marginal Gaussian
covariance to include the equivalent latent and parameter terms.
The paired oracle checks each returned SD at the R solution and on
an independently fitted ordinary Julia model.
