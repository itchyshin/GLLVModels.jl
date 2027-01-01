- **`fit_gamma_gllvm_grouped_cov`: unidentified large shapes report not converged (refs #1451).**
  When a fitted shape is above `1e5` and the Laplace log-likelihood is nearly flat in
  `log α`, the fit keeps the maximised log-likelihood and reports `converged = false`.
  A large shape that the data still identify, as on near-deterministic responses, stays
  converged. The `1e5` warning itself still does not change `converged`.
