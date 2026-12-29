# Fixed-effect covariance from variational fits

The public `vcov(fit)` and `confint(fit)` calls report covariance
and Wald intervals for the fixed effect in each measured response.
The calculations use the same fitted objective as the ordinary
wide variational model. The interval matrix keeps the pinned
coefficient labels and the order and repetitions of `parm`.
The optional report records the route and marks it uncalibrated.

Write the Hessian for unit `i` in global and unit posterior
coordinates as blocks `Aᵢ`, `Bᵢ` and `Cᵢ`. The profiled
information is the sum of `Aᵢ - Bᵢ * (Cᵢ \ Bᵢ')`. The count
implementation assembles one unit at a time. It differentiates
the fitted observation expectation and unit's Gaussian KL
term. The fitted loading coordinates stay in the global block.
For Gaussian and Lognormal data the exact Gaussian posterior
gives the same profiled objective as the marginal likelihood.
The Lognormal change-of-variable term is constant in these
coordinates. The implementation groups units by observed
responses and retains residual log SDs in the information.
Completely unmeasured units contribute zero.

Fixed-effect covariance is the corresponding submatrix of the
inverse global information. Julia requires finite information,
solvable unit blocks and a positive-definite global factor.
It solves only for the selected block of columns. The check
covers ranks one and two, measured masks, and the fitted count
objective including both supported binomial evaluation methods.

Pinned R code is in `R/va-intervals.R` and `R/va-methods.R`
at `217a2e6b3408e050da44018af4387ef4a8a3dc96`. The exact-engine
and independent-fit comparisons are in the paired
`tools/r_oracle/variational_wald.R` and `.jl` scripts. The
fixed-effect covariance is available on the checked JJ route
even though the posterior score SDs are unavailable.
