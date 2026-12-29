# NB2 response sizes in ordinary wide variational fitting

The explicit wide route estimates `aⱼ = log(rⱼ)` for each count
response. Conditional on the latent score, the mean is `exp(η)`
and the variance is `exp(η) + exp(2η)/rⱼ`. The low-level
`fit_nb_gllvm_va` keeps its existing shared-size model.

For one measured count `y`, write `r = exp(a)` and
`z = η - a`. The expected log density under the unit's Gaussian
score posterior is

```text
S(r, y) - log Γ(y + 1) + y E[η] - (y + r) E[softplus(z)]
S(r, y) = log Γ(r + y) - log Γ(r) - y log(r)
```

The expectation uses the same seven-node Gauss–Hermite evaluator
and small-variance expansion as the other wide count fits. Rank
two retains a full Cholesky factor for each unit. The profile solver
optimizes each unit's posterior and differentiates the bound at that
posterior to update intercepts, loadings and response sizes.

The log-size score uses

```text
dS/da + y E[logistic(z)] + r E[logistic(z) - softplus(z)]
```

The last difference cancels to second order when the mean-to-size
ratio is small. The limit is evaluated with a series in that ratio.
The shifted Gamma term reuses the existing bounded rising-factor
series at large size and otherwise uses log Gamma or its Stirling
difference. The cost of evaluating that term is independent of the
count.

The reference is pinned gllvmTMB
`217a2e6b3408e050da44018af4387ef4a8a3dc96`,
`inst/tmb/gllvmTMB_va_r3.cpp`, the `fam == 5` branch and
`va_r3_lgamma_shift`. The Julia checks compare the objective at the
retained R coordinates as well as independently fitted results.
