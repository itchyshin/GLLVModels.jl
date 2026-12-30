# Nested Poisson quadrature at the unique-variance floor

This continuation reuses the nested Poisson objective and profile from
`2ebd3eacd245301296a6ef64b8ac69e718d8cf9a`. The public formula paths
fit complete rank-one Poisson counts with one unit-level loading axis
and per-response unique variances. The likelihood is unpenalised.

For response (t) and unit (i), the conditional log mean is
`β[t] + λ[t] * z[i] + u[t,i] + offset[t,i]`. The common `z[i]` has
unit normal variance, and the independent `u[t,i]` has variance
`ψ[t]`. The same quadrature likelihood evaluates both unrestricted
and constrained fits.

A small derivative with respect to log SD can occur near zero while
the objective is still decreasing on the variance scale. When
moving a fitted variance to the numerical floor improves the
objective, the fitter re-estimates the other coordinates at that
floor. It keeps the refit only if it converges, improves the objective
and a small increase in each fixed variance does not improve the
objective. An exact zero is used for a focal grid point at zero.

The `1e-6` SD floor and the `1e-6` likelihood improvement needed
for `better_than_fit` follow gllvmTMB
`217a2e6b3408e050da44018af4387ef4a8a3dc96`, specifically
`R/aghq-poisson-unique.R` and `R/aghq-psi-profile.R`. A fitted
SD at the floor contributes the zero grid point. Explicit user
grid values are preserved. The Julia native rule can also start
a profile from a loadings-only fit with the other unique variances
fixed at zero.

The paired fixture checks retained labels, the fitted floor,
the profile columns and statuses, and likelihood differences
in both layouts. It does not calibrate inference on the boundary.
