- **`spatial_cov` accepts kernel names as strings; `relatedness_cov` refuses non-finite input.**
  `kernel = "exponential"`, `"gaussian"` or `"matern"` (any case) now works. A `NaN` or `Inf` in
  the relatedness matrix, or `jitter = Inf`, used to give a matrix with non-finite entries and is
  now an `ArgumentError`. Results for finite input are unchanged.
