- **`fit_isdm_gllvm`: checked ranks, limits and starts, and more extractors (refs #2206).**
  `IsdmFit` gains `coefnames`, `modelmatrix`, `response`, `dof`, `dof_residual`, `deviance`,
  `aic` and `bic`, and the starts may be spelled `Lambda_init` and `log_diag_init`. These now raise
  `ArgumentError` or `DimensionMismatch`: a rank outside `0:p`; a Boolean `K`, `iterations`,
  `newton_maxiter` or `g_tol`; negative `iterations`; `g_tol = Inf`; `newton_maxiter` below 1
  when `K > 0`, or negative when `K = 0`; a `NaN` or infinite value in a start the model uses,
  including a single `-Inf` log SD; and a wrongly shaped start, including a `b_init` that is
  too long in a model with no latent factor. Some of these give a correct answer on `main`
  today, for example a Boolean read as 0 or 1, or extra `b_init` entries that are ignored.
