# Gaussian dependent units with a known observation SD

For one response vector per unit, write the marginal covariance as
`C = B + e² I`, where `B` is the fitted unit covariance and `e > 0`
is the supplied observation SD. With an intercept per response, the
estimate of the mean is the sample mean. Let `s_i` be the eigenvalues
of the centered ML sample covariance. The constrained Gaussian
likelihood gives `max(s_i, e²)` as the marginal eigenvalues in that
same basis. Its log determinant is the sum of the log marginal
eigenvalues, and its quadratic term is the unit count times the sum
of the ratios of sample to marginal eigenvalues. Compute these eigenvalues
from the singular values of the centered data to preserve small
directions. Centering leaves at most one fewer direction than units.
Any omitted null direction contributes `log(e²)` to
the log determinant and zero to the quadratic term.

The unit covariance uses eigenvalues `max(s_i - e², 0)`. The fixed
observation SD contributes to the residual variance share and has
no fitted coordinate. The reported model dimension counts the response
intercepts and the full symmetric unit covariance. A binding covariance
floor gives a boundary estimate, where this identity for the point
fit does not establish a Wald or convergence diagnostic.

The pinned gllvmTMB commit is
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. Its public
`known_sigma_eps` option identifies this comparison. Omitting that
option leaves the unit and observation covariance split unidentified
for a single response vector at each unit. The pinned R optimizer can
return different splits with the same marginal likelihood. Replicated
units, uncertainty, and omitted-scale behavior have separate scope.

For conditional point predictions, multiply the centered response by
`B C⁻¹` in the fitted spectral basis and add the mean. An unseen unit
has no fitted mode and uses the mean. The pinned prediction SE holds
unit effects fixed even when the point estimate includes them. The
estimated mean covariance is `C/n` for a complete response grid,
so the reported SE is the square root of that diagonal. This gives
the fixed-mean SE, separate from random-effect uncertainty.

For the exact conditional residual, evaluate the standard normal CDF
at the centered observation divided by the known observation SD.
The report retains both raw CDF bounds. Clamp the probability to
machine epsilon and one minus machine epsilon before reporting
the uniform coordinate or its inverse normal transform. The input
row permutation governs the reported row numbers and response filter.

When the known SD is below the square root of machine epsilon times
the response scale, calculate the standardized residual directly
from the fitted data SVD. Each retained singular direction uses
`e/s` when the unit variance is positive, or `s/e` at the floor.
This preserves the small residual without subtracting nearly equal
training values. The ordinary-scale report uses conditional predictions
directly, as the pinned R code does.

Conditional simulation adds one observation normal per input row.
Marginal training draws use a lower unit covariance factor and
draw group normals before observation normals. QR of the transposed
fitted spectral factor yields the lower factor without forming a
Gram matrix. The fit's unit covariance is invariant to independent
sign changes of those columns. The reference optimizer can change
them with almost the same covariance, so reproducing its exact
marginal stream can require supplying the diagonal loading signs.

For simulation ranks, first simulate all training rows. After
filtering to the requested responses, draw uniforms with seed plus
one. The numerator is the number of draws below the observed value
plus a uniform draw between zero and one plus the number of ties.
Divide by the number of simulations plus one, then clip.
