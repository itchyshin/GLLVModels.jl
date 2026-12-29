# Response sizes in wide zero-truncated NB2 variational fitting

The explicit wide route estimates one size `r = exp(a)` for each
positive count response, with `a` the fitted log size. The log link
`η` gives the underlying NB2 mean `exp(η)` before conditioning
on a positive count. The ordinary wide likelihood route keeps its
existing integration and dispersion options.

Let `z = η - a`, `s = softplus(z)`, `p = logistic(z)`, and
`c = r s`. The zero mass before truncation is `exp(-c)`.
Write `S = log Γ(r + y) - log Γ(r) - y log(r)` and
`h = s / exp(z)`. The conditional log density is

```text
S - log Γ(y + 1) + (y - 1) η - y s - log(h) - log(expm1(c) / c).
```

For the derivatives, let `δ = 1 - p/s` and
`E = c / (1 - exp(-c)) - 1`. Then the log-mean and log-size scores
respectively are

```text
(y - 1) - y p + δ - E (1 - δ)
dS/da + y p - δ (1 + E).
```

The shifted Gamma term uses the existing NB2 evaluator. Series
for `log(h)`, `δ` and the relative exponential avoid subtracting
rounded quantities at small rates. Both ranks use seven-node
Gauss–Hermite quadrature with the pinned small-variance floor.
Rank two retains a full score covariance for each unit.

The reference is gllvmTMB
`217a2e6b3408e050da44018af4387ef4a8a3dc96`,
`inst/tmb/gllvmTMB_va_r3.cpp` in the `fam == 11` branch.
The scalar derivatives and objective at retained R coordinates
are verified independently of the agreement of fitted sizes near
the Poisson limit.
