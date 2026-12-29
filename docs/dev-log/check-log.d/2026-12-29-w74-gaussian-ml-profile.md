# Wave 74 Gaussian ML profile precision

- Julia 1.13.5 on macOS with `--check-bounds=yes`, one OpenBLAS thread
  and four Julia threads passed 2,985 assertions. The new
  `test_w74_gaussian_ml_profile.jl` passed 23, assignment passed 2,874,
  `test_profile_quad_cancellation.jl` passed 16, profile internals
  passed 21, REML passed 40, and Aqua/JET passed 11.
- The initial regression file gave 9 passes, 2 failures and 2 errors on
  `b4dcbe1`. It caught zero profiled variance and a negative cached
  quadratic after translation within the fixed-effect design.
- Dense base R 4.6.2 agreed with the stored gllvmTMB ML and REML criteria
  within `5.87e-11` at the fitted ratios. The pin is
  `79f276a56ed3c2c48fadc38c96e6e0feb514a668`.
- Full `Pkg.test()` and full core runs remain unverified. See the
  [after-task report](../after-task/2026-12-29-w74-gaussian-ml-profile.md).
