- **Delta-Gamma AGHQ: the large-shape Gamma density stays finite when `exp(eta_c)` over- or underflows (refs #1175).**
  From shape 1e3 the AGHQ cell evaluated the stable Gamma density at `mu = exp(eta_c)`. That gave
  `NaN` once `exp(eta_c)` overflowed or underflowed, and `-Inf` when `y / mu` was below about 1e-16,
  although the density is finite. The cell now uses a log-mean form, `log r = log(y) - eta_c`, outside
  the range where the old call is accurate. Values are bit-identical where `mu` is a normal float
  and `1e-3 < y / mu < 1e300`, so ordinary fits do not move.
