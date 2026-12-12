- **Ctrl-C is no longer swallowed by bare `catch` blocks in 4 source files.**
  `fit_verdict.jl`, `grouped_laplace.jl`, `model_comparison.jl` and
  `flag_unreliable_loadings.jl` turned any error, including `InterruptException`,
  into a fallback (`Inf`, `nothing`, `missing`, a failure record). These 18 sites
  now rethrow `InterruptException` first; other errors take the same fallback.
