# Wide Tweedie variational dispersion and power

Use the ordinary wide `gllvm` call with `integration = :va`.
The conditional mean is `exp(eta)`. Each response has dispersion
`phi = exp(logphi)` and variance `phi * exp(eta)^p`. A measured
zero has positive mass. A negative measured response is outside
the support.

For power `p`, write `q = 1 - p` and `t = 2 - p`. The
conditional log density is `log A(y, phi, p) + u/q - h/t`, where
`u = y * exp(q * eta - logphi)` and `h = exp(t * eta - logphi)`.
The existing differentiated Tweedie series gives the normalization
and its log-dispersion and power derivatives. The remainder's
location, log-dispersion and power scores are respectively
`u - h`, `-(u/q - h/t)` and
`u * (1/q^2 - eta/q) - h * (1/t^2 - eta/t)`. Only the kernel
depends on the quadrature node. The two ranks use the pinned
seven-node rule and a projected-variance floor of 1e-12.

The free power uses the existing smooth Julia map corresponding
to the pinned R implementation. The outer parameter blocks are
log dispersion and raw power, each in response order. The latter
is a coordinate on the bounded transform. A fixed power uses the
same limits and leaves out the second block. Rank two keeps its
full posterior covariance.

The existing differentiated normalizer has a bounded summation
window. Trial parameters are rejected when a curvature estimate
puts the series beyond that window. Work on the small-dispersion
density in #1177 belongs to its separate lane.

Reference: `fam == 6` in `inst/tmb/gllvmTMB_va_r3.cpp` and
`R/families.R` at gllvmTMB
`217a2e6b3408e050da44018af4387ef4a8a3dc96`.
