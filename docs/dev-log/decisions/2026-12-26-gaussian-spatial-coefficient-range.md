# Spatial range for Gaussian response coefficients

The covariance across responses and coefficient basis is
`K(κ) ⊗ Σ`. The projection at the supplied response locations is
`C = A Q(κ)⁻¹ A'`. Scale `C` by the inverse standard deviations
on both sides to form the unit-diagonal matrix `K(κ)`.

The fitting coordinates are the residual log SD, the existing
coefficient covariance coordinates and `η = log(κ)`. The
precision is `Q = κ⁴ M + 2κ² G + G M⁻¹ G`, with lumped mass
matrix `M` and stiffness matrix `G`. Hold the mesh fixed while
estimating `κ`. The reported range is `sqrt(8) / κ` in the units
of the supplied coordinates.

For a first derivative in `η`, solve `U = Q⁻¹ A'` and form
`dC = -U' (4κ⁴ M + 4κ² G) U`. Differentiate the variance
normalization as well and set the derivative of the unit diagonal
to zero. The sparse factorization operates on real matrices. Its
first derivative feeds the existing Gaussian coefficient likelihood.

The reference is the spatial response coefficient block in the
pinned gllvmTMB `src/gllvmTMB.cpp` at
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. The Julia route uses
its existing Gaussian projection and SPDE matrix builders. Verification
reuses the same triangulation to hold the discretization fixed.
