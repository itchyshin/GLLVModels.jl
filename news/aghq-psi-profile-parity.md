- **`aghq_psi_profile`: added rank-1 Poisson AGHQ unique-variance profiling.**
  Profiles one trait's unique variance (`psi`) across a nonnegative variance
  grid (automatically including `0.0` and the fitted variance) using nested
  AGHQ, returning a Tables.jl-compatible table with `trait`, `variance`, `nll`,
  `delta_nll`, and `status` (`"ok"`, `"failed"`, or `"better_than_fit"`).
