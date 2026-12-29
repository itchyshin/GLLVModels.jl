# Profile total unit variance through ordinary Julia fits

The checked gllvmTMB implementation is `R/profile-derived.R` at
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. For response (j), the
unit-tier target is `sum(abs2, Λ[j, :]) + ψ[j]^2`. The independent
observation variance contributes to the likelihood and lies outside this
target. The report keeps the pinned response order, requested index
order and `route-only` designation.

The Julia optimizer uses the log of the target variance as a coordinate.
If `q = q_requested + h/1000` and `z = Λ[j, :]/ψ[j]`, decode
`ψ[j]^2 = exp(q)/(1 + sum(abs2, z))` and `Λ[j, :] = ψ[j]*z`.
The penalty `h^2` equals the pinned penalty of one million times the
squared log-variance displacement. A common diagonal replaces the
variance of every response. A response-specific diagonal replaces the
selected variance only. The likelihood uses the observed subvector for
each missingness pattern and caches its sufficient statistics. Both
optimizers evaluate the unpenalized likelihood at the penalized refit
and accept a finite result within 0.05 log units of the requested target.
Julia uses BFGS and pinned R uses nlminb, so the refit paths can differ.

Both routes use a bracketing tolerance of 0.005 on log variance and
report a failed interval as unavailable. Checks cover a common
rank-zero diagonal, wide and retained-long rank-one fits, and a rank-two
wide fit with missing response cells. The paired tests establish the
checked point estimates and endpoint agreement at that tolerance.
Coverage and other variance tiers remain open.
