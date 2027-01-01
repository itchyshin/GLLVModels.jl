- **`fit_dep_gllvm`: R's family, link and Hessian names, and input checks (refs #2227).**
  `family` may be `:gaussian` or `"gaussian"`, `link` and `hessian` take symbols or strings.
  An empty `Y`, a `λ_init` that is not a `p × p` matrix with a finite lower triangle, and a
  non-positive `σ_eps_init` raise `ArgumentError`.
