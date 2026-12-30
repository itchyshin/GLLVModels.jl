- **`fit_studentt_gllvm`: new `n_init` keyword for several starts (refs #1153, #2173).** The single
  default start can end several log-likelihood units below a better maximum while reporting
  `converged = true`, for example with the default shared scale. `n_init = k` fits from `k` starts
  and keeps the best; it also passes through `fit_gllvm`. The default stays at `1`, so existing
  results do not change. A start that did not converge and has a σ below 0.001 of the response spread
  (a scale running to zero) ranks below all others, so that its large log-likelihood does not win.
  Among the rest, a converged start, or one with an estimated `ν` at the Gaussian limit (returned
  with `converged = false`), is chosen over any other, even one with a higher log-likelihood.
  When no start converges, the start with the highest log-likelihood is kept, and it can have a σ
  close to zero (above the 0.001 threshold); do not read its estimates.
  With several starts, only the warnings of the returned fit are shown.
