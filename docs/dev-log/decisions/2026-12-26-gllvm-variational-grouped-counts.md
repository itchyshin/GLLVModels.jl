# Grouped beta-binomial and zero-truncated Poisson variational fits

The grouped beta-binomial route uses the successes and trial
counts already parsed by the ordinary wide grouped binomial route.
For a measured count pair, write `n = y + f`, log precision `a`,
and `p = logistic(η)`. With
`S(r, k) = log Γ(r + k) - log Γ(r) - k log(r)`, one conditional
log density is

```text
log choose(n, y) - S(exp(a), n)
  + y log(p) + S(exp(a) p, y)
  + f log(1 - p) + S(exp(a) (1 - p), f).
```

Combine each count times its log probability with its rising
Gamma term. When a positive endpoint count has a tiny shape,
use the Gamma recurrence at `1 + shape` to keep the remainder
finite. The precision derivative vanishes for a single trial.
The fitted result keeps the pinned log-precision convention
`a = 1` when every measured group for a response has one trial.
Zero-trial cells enter the mask.

For zero-truncated Poisson, let `λ = exp(η)` be the
untruncated rate. The conditional log density is
`y η - λ - log Γ(y + 1) - log(1 - exp(-λ))`. The score is
`y - λ / (1 - exp(-λ))`. For small `λ`, use the series for
`log(λ / expm1(λ))` and subtract the lower endpoint from
the score before evaluating the remaining terms. This route
has no estimated dispersion coordinate.

Both wide routes use seven-node Gauss–Hermite quadrature
and the pinned small-variance floor. The unit posterior keeps
its full covariance at rank two. The source reference is
`inst/tmb/gllvmTMB_va_r3.cpp` in gllvmTMB
`217a2e6b3408e050da44018af4387ef4a8a3dc96`, branches
`fam == 8` and `fam == 10`.
