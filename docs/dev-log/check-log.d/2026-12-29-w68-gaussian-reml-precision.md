# Wave 68 Gaussian likelihood at small residual SD

The non-phylogenetic Gaussian marginal now evaluates its quadratic form as the
weighted conditional residual sum of squares plus the latent score sum of
squares. This also corrects the marginal term used by `gaussian_reml_loglik`.

- Julia 1.13.5, four Julia threads and one OpenBLAS thread. The new test failed 14 of 23 assertions at the starting commit and passed all 23 after the change.
- At residual SD `1e-8`, the original REML value was `172.94571417881707`. Base R gave `174.5082141704646`. The new Julia result agrees with base R and the dense BigFloat calculation within `1e-9` absolute error at all four tested scales.
- The existing gllvmTMB 0.9.1 pin also passes when the Julia likelihoods are evaluated at the stored R parameters. An independent dense base R calculation differs from its stored REML value by `2.73e-12`.
- The focused suite passed 3,345 assertions, including 2,874 for test-file assignment and 11 for Aqua/JET. The serial package suite was stopped when live CI timings showed it would exceed the estimate.
