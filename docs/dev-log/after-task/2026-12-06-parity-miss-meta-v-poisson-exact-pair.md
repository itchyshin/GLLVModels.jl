# After Task: parity miss_meta_V Poisson known-V and exact-pair marginal

## Goal

Pin a Poisson known-V Laplace fit (log link, `V` on the linear predictor) and the `known_sigma_eps == 0` paired-kernel Gaussian marginal against gllvmTMB. Both fits stay unexported.

## Implemented

`_fit_poisson_known_v` maximises the Laplace marginal of

```math
\eta = X\beta + e,\quad y \sim \mathrm{Poisson}(e^{\eta}),\quad e \sim N(0,\ V + 10^{-8} I).
```

The `1e-8` diagonal is the same `equalto` preparation as the Gaussian known-V fit. The mode solves `V^{-1} e = y - \mu`. Standard errors are the observed Hessian of that marginal in `β`.

`_fit_gaussian_exact_pair` is the dense marginal used when `known_sigma_eps` is 0 and exactly two rank-1 `kernel_latent` tiers have `unique = TRUE`:

```math
\Sigma_{ij} = \sum_{r=1}^{2} \Sigma^{(r)}_{t_i t_j} K^{(r)}_{u_i u_j} + V_{ij},
\quad \Sigma^{(r)} = \lambda^{(r)}{\lambda^{(r)}}^\top + \mathrm{diag}(\psi^{(r)}).
```

`σ` is fixed at 0. `V` is not ridged. The negative log-likelihood is the ordinary MVN `0.5 (n log(2π) + logdet + quad)`.

`@formula` does not desugar `meta_V`. Nothing new is exported.

## Mathematical Contract

Poisson log-likelihood matches gllvmTMB family id 2: `y η - exp(η) - lgamma(y+1)`, plus the Laplace correction `0.5 logdet(V) + 0.5 e' V^{-1} e + 0.5 logdet(H)` with `H = diag(μ) + V^{-1}`. The `n log(2π)` terms from the random-effect prior and the Laplace determinant cancel, as in TMB.

The exact-pair formula matches the dense branch of the paired-kernel marginal (`exact_has_known_V == 1`), not a `V`-only GLS and not the Gaussian `σ²` fit. Rank greater than 1 is refused.

## Files Changed

- `src/meta_v_extra.jl` — both internal fits
- `src/GLLVModels.jl` — include only; no export
- `src/meta_v.jl` — docstrings name the unexported fits
- `test/auto/test_parity_miss_meta_V.jl` — structural checks and pins
- `test/fixtures/parity_miss_meta_V/` — Poisson and exact-pair generators, TOML, PROVENANCE
- `docs/src/api.md`, `docs/src/structured-dependence.md` — the fits are internal
- `docs/dev-log/check-log.md`

## Tests Added

The Poisson pin compares four gllvmTMB fits (diagonal `meta_V`, the same data via `meta_known_V`, `block_V`, and `~ 0 + trait + x`) on `β`, `se(β)`, and logLik.

The exact-pair pin evaluates the Julia marginal at gllvmTMB's reported `(β, θ, ψ)` and compares that logLik. From-scratch coefficients are not asserted. See DECISIONS.

## Benchmark Numbers

Benchmarks: N/A. Neither fit is on the latent-variable hot path. Poisson pins use `n = 12`. The exact-pair likelihood pin uses `n = 72`.

## R-Parity Verdict

Poisson: within the scorecard comparator on coefficients, coefficient SEs, and logLik. ML versus ML, Laplace versus Laplace.

| Quantity | max abs | max rel |
| --- | --- | --- |
| coefficients | 4.393e-7 | 3.305e-6 |
| coefficient SEs | 6.461e-8 | 1.123e-7 |
| logLik | 9.184e-13 | 7.081e-14 |

Exact pair: the marginal log-likelihood at the reported parameter vector is within the comparator. `sigma_eps` in the fixture is 0.

| Quantity | max abs | max rel |
| --- | --- | --- |
| logLik at reported `(β, θ, ψ)` | 1.421e-14 | 1.220e-16 |

Comparator: `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`. No ADEMP cell. The scorecard file was not edited.

From-scratch LBFGS on the exact-pair fixture, not asserted:

| Quantity | max abs | note |
| --- | --- | --- |
| logLik | 0.453 | Julia `-116.891`, gllvmTMB `-116.438` |
| coefficients | 0.112 | |
| loadings `θ` | 2.382 | sign-aligned on the first loading of each kernel |
| `ψ` | 1.357 | four of six gllvmTMB `ψ` are 0; Julia `ψ` is `exp(log ψ)` |
| SEs | NaN | Julia Hessian is not positive definite; `converged` is false |

## JET / Allocs / Aqua Verdicts

- JET: not run
- Allocs: not run — not a hot path
- Aqua: not run — no new export

## Checks Run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4
julia --project=. --startup-file=no -e 'include("test/auto/test_parity_miss_meta_V.jl")'
# 225 passed, 0 failed, 0 errored, 25.6s
#   markers 8, block_V fixture 22, closed form and refusals 22,
#   Gaussian known-V fit 74, Gaussian refusals 6,
#   Poisson structural 12, exact-pair structural 14,
#   Poisson pin 53, exact-pair logLik pin 14

julia --project=. --startup-file=no -e 'include("test/test_spatial_cov.jl")'
# 409 passed, 0 failed, 0 errored, 32.8s
```

Julia 1.10.10. R 4.3.3. gllvmTMB 0.9.1 at `79f276a56ed3c2c48fadc38c96e6e0feb514a668`. TMB 1.9.25. `TMB::openmp(1)`.

## Consistency Audit

No README, CLAUDE.md, AGENTS.md, or export-list edit. `docs/src/api.md` and `docs/src/structured-dependence.md` say both fits exist and are not exported, and that `@formula` does not desugar `meta_V`. Stale-wording scan: `rg "known-V fit is not implemented|meta_V is not" README.md docs src` hits only the historical check-log line from the marker-only slice, which is left as written.

## GitHub Issue Maintenance

No issue action. Follow-up comment on draft PR #1665. The scorecard branch was not edited. PRs #1649, #1657, #1658, #1659, and #1681 were not touched.

## What Did Not Go Smoothly

A two-trait exact-pair draw (seed 151, `K_tip = I`) converged with `pdHess = FALSE` because unique variances sat at 0. Seed 221 (24 species, three traits, two AR kernels) has `pdHess = TRUE`, but four of six `ψ` are still 0. Julia's `exp(log ψ)` start does not reach that boundary solution.

## Team Learning

Pin the exact-pair route by evaluating the marginal at gllvmTMB's parameter vector. A boundary `ψ` is not a coefficient pin.

## Remaining Risks

- Callers cannot reach either fit without an unexported name.
- `@formula` still does not accept `meta_V`.
- Exact-pair coefficients and SEs are not pinned.
- Rank greater than 1 is not implemented.
- Full suite, JET, and Aqua were not run.

## Known Limitations

The public entry point and the formula grammar are unchanged. `type = "proportional"` is still refused by the marker constructor.

## DECISIONS proposal

Do not assert from-scratch exact-pair coefficients or standard errors, and do not change the fitter.

What: gllvmTMB's `nlminb` fit of the seed-221 fixture reports four `ψ` values at the box bound 0, with `pdHess = TRUE` and logLik `-116.437844549282`. Julia LBFGS on `ψ = exp(log ψ)`, from the same start gllvmTMB uses (`β` from `X\y`, first loading of each kernel `0.5`, `ψ = 0.1`), stops at logLik `-116.891025188242` with a Hessian that is not positive definite.

Why the likelihood is still the right object: `_exact_pair_marginal_nll` at the reported `(β, θ, ψ)` matches `logLik` with max abs diff `1.421e-14`.

Recommendation: keep that likelihood pin. Do not switch Julia onto a bound-constrained `ψ` or add multi-start in order to copy a boundary mode. A later fixture whose every `ψ` is interior can pin coefficients.

No public API, default, or tolerance change is proposed.

## Next Command

Leave both fitters unexported until a maintainer asks for `@formula` support.

## Rose Verdict

Rose verdict: PASS WITH NOTES — Poisson coefficients, SEs, and logLik are pinned; the exact-pair marginal matches gllvmTMB at the reported parameters; from-scratch exact-pair coefficients are not asserted; both fitters are unexported; full suite, JET, and Aqua were not run.
