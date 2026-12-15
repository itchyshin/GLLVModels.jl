- **Two-part and zero-inflated Laplace kernels: accurate `log(1 − π)` at a large occurrence predictor.** In the delta-lognormal, delta-Gamma, hurdle-Poisson, hurdle-NB, Beta-hurdle, ZIP, ZINB and ZIB kernels (and the `zi_*()` routes that reuse them) the term is computed as `−η − log(1 + e^{−η})` once the occurrence predictor η is above 8.
  The old `log1p(-π)` lost about `eps·e^η` per cell (1e-7 at η = 20, 2e-3 at the cap of 30), which made the per-site mode search fail and the Laplace value `-Inf` at parameter values where gllvmTMB's objective is finite.
  Values at η ≤ 8 are bit-identical.
