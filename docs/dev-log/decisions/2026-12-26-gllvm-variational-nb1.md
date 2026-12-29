# Response-specific dispersions in wide NB1 variational fitting

The conditional count mean is `μ = exp(η)` and the variance is
`μ * (1 + φ)`. The response-specific dispersion is `φ = exp(a)`.
At each quadrature node the negative-binomial size is `r = μ / φ`.
Write `h = softplus(a)` and define the normalized log rising product
`R = logΓ(r + y) - logΓ(r) - y * log(r)`. The conditional log density is

```text
R - logΓ(y + 1) + y * (η - h) - r * h.
```

The derivative in `η` is the log-size derivative of `R` plus
`y - r*h`. The derivative in log dispersion is the negative
log-size derivative of `R` minus `y * logistic(a)` and
`r * (logistic(a) - h)`. Near the Poisson limit the last difference
uses its power series in `φ` before multiplying by the mean. When
size is very small, the leading factor of the rising product is
`r` and the remaining factors approach `(y-1)!`. This keeps the
score defined for a positive count when size underflows.

The public variational entry is `gllvm` with `family = nbinom1()`
and `integration = :va`. It reuses the existing `NB1()` marker.
The fit uses seven Gauss–Hermite nodes and the pinned projected-variance
floor, with full rank-two posterior covariance. Its summary estimates
one `log_phi_nbinom1` per response. The established native fitting
and reporting defaults are preserved.

Reference: `fam == 15` in `inst/tmb/gllvmTMB_va_r3.cpp` at
gllvmTMB `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
