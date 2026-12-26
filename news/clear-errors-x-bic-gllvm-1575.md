- **`fit_gllvm(Y; X = ...)`: a clear error for families that take no `X` there (refs #1575).** The
  call ended in a raw `MethodError`. The message now names the calls that fit covariates for that
  family, or says that there is none yet. `X = nothing` is the same as leaving `X` out.
- **`bic(fit)` on a Poisson fit or a `fit_gllvm_cov` fit is a clear error (refs #1546, refs #1561).**
  These fits do not store the number of observations. The message asks for `bic(fit, Y)` or
  `bic(fit, n)`.
- **`gllvm(Y; ...)` without a formula is a clear error (refs #1578).** The message names
  `fit_gllvm(Y; family, K)`, which takes a matrix.
