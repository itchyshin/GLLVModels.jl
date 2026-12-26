- **`fit_gaussian_column_coef` starts from its intended values.** The fit never stored the starting
  values of the covariance, so it started from arbitrary memory contents. Some fits then stopped with
  "did not find a finite optimum" or `AssertionError: isfinite(phi_c) && isfinite(dphi_c)`, and
  repeating the same call could work. Repeated calls now give the same result. If the default line
  search still fails on a start (1 of 2400 simulated fits), that start is repeated with backtracking.
