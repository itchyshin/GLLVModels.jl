- **`fit_isdm_gllvm`: checked ranks, limits and starts, and more extractors (refs #2206).**
  `IsdmFit` gains `coefnames`, `modelmatrix`, `response`, `dof`, `dof_residual`, `deviance`,
  `aic` and `bic`, and the starts may be spelled `Lambda_init` and `log_diag_init`. A rank
  outside `0:p`, Boolean or out-of-range controls, `g_tol = Inf`, and non-finite or wrongly
  shaped starts now raise `ArgumentError` or `DimensionMismatch`.
