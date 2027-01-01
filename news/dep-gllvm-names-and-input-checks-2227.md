- **`fit_dep_gllvm`: R's family, link and Hessian names, and input checks (refs #2227).**
  `family` may be `:gaussian` or `"gaussian"`, `link` and `hessian` take symbols or strings.
  An empty `Y`, a `λ_init` that is not a `p × p` matrix with a finite lower triangle, and a
  non-positive or non-finite `σ_eps_init` raise `ArgumentError`. The `σ_eps_init` check also
  applies without `λ_init`, where `main` does not use the value and fits correctly. A
  `λ_init` of another shape but the same packed length (3 × 1 when `p = 2`) was also
  accepted as a start before.
