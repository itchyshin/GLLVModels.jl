- **`fit_gaussian_column_coef` starts from its intended values.** The starting values of the covariance
  were never stored, so the fit started from arbitrary memory contents. Some fits then stopped with
  "did not find a finite optimum" or `AssertionError: isfinite(phi_c) && isfinite(dphi_c)`, and
  repeating the same call could work. Repeated calls now give the same result.
