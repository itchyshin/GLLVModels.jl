- **Cross-lineage and block-correlation extractors refuse inputs they used to pass through (#2164).**
  `extract_Gamma`, `predict_cross_covariance`, `extract_cross_correlations` and
  `extract_coevolution_modules` now raise `ArgumentError` for non-finite loadings,
  covariances or kernel entries, Boolean column indices, and empty or repeated trait
  names (in `trait_names` or in a name selector). For a kernel-tier fit,
  `extract_cross_correlations` also refuses a selected trait with zero shared variance,
  where it used to return `NaN` in that row or column. Finite results are unchanged
  up to rounding.
