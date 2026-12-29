# Response precision in wide Beta variational fitting

The explicit wide variational fit uses a logit conditional mean
and one precision `ϕⱼ` for each response. For predictor `η`, set
`p = logistic(η)`, `q = logistic(-η)`, `a = ϕⱼ p`, and
`b = ϕⱼ q`. The observed support is the open interval `(0, 1)`.
The ordinary low-level `fit_beta_gllvm_va` keeps its shared precision.

For one measured proportion, the conditional log density is

```text
log Γ(a + b) - log Γ(a) - log Γ(b)
  + (a - 1) log(y) + (b - 1) log(1 - y).
```

The Julia and R wide routes use seven-node Gauss–Hermite quadrature
and the same variance floor in the projected score posterior.
The two shape parameters are computed from separate log probabilities.
The shared posterior solver keeps the full Cholesky factor at rank two.

For the score, let `A = a [ψ(a + b) - ψ(a) + log(y)]` and
`B = b [ψ(a + b) - ψ(b) + log(1 - y)]`. The logit derivative
is `qA - pB`. The log-precision derivative is `A + B`.
A scaled digamma recurrence avoids forming an infinite reciprocal
for tiny positive shapes. At large shapes, the log-precision score
uses the same stable deviance as the native density, plus the
digamma corrections. The logit score uses the corresponding
log ratios and corrections. With one large shape and one small
shape, the large shape uses the digamma difference in the form
`log1p(other / shape)` plus the asymptotic corrections. This
preserves the score even when adding the smaller shape leaves the
larger one unchanged in floating-point arithmetic.

The reference is gllvmTMB
`217a2e6b3408e050da44018af4387ef4a8a3dc96`,
`inst/tmb/gllvmTMB_va_r3.cpp`, the `fam == 7` branch and
`va_r3_lgamma_beta_const`. Compare the objective at the
retained R parameters before comparing independent fitted solutions.
