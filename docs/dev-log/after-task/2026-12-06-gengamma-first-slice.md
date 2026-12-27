# After task: gengamma first slice (miss_family_gengamma)

## Goal

Add the plain generalised-gamma family as a first slice, matching the
Prentice mean parameterisation named by gllvmTMB's `gengamma()`, and pin
the density plus an independent-trait fit. Mixture and delta variants stay
out.

## Implemented

- `gengamma()` / `GenGamma`, links `log` (default), `identity`, `inverse`.
- `gengamma_logpdf` and `gengamma_independent_loglik`.
- `fit_gengamma_independent`: per-trait `(μ, σ, Q)`, no latent variable.
- `fit_gllvm` throws and points at that fitter.
- `InverseLink` for the documented inverse link.
- R generator and CSV fixtures under `test/parity/fixtures/gengamma/`.
- `test/test_gengamma_parity.jl`.

gllvmTMB does not evaluate this density (FAM-19, constructor-only). The
fixture implements the published formula and checks it against
`stats::dgamma` when `Q = σ` and `stats::dlnorm` when `Q → 0`.

## Local checks

Julia 1.10.10, R 4.3.3, one BLAS thread, at most four Julia threads.

`julia --project=. --startup-file=no -e 'include("test/test_gengamma_parity.jl")'`

382 passed, 0 failed, 0 errored.

`include("test/test_issue_721_link_docs.jl")`: 7 passed, 0 failed.

Full `Pkg.test` was not run.

Numeric maxima against the fixture, comparator
`|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`:

| Quantity | max abs | max rel |
| --- | --- | --- |
| Density grid, Julia vs R formula | 6.963e-13 | 9.220e-14 |
| Same grid vs `dgamma` / `dlnorm` where defined | 1.421e-14 | (within the abs figure) |
| Independent loglik at the shared true parameters | 3.411e-13 | 1.406e-15 |
| Independent fitted loglik | 6.227e-11 | 2.594e-13 |
| Link intercept, σ, Q, and mean | 1.075e-6 | 1.396e-6 |

## Left for a later slice

Latent (`K > 0`) Laplace fit, `fit_gllvm` actually fitting the family,
confidence intervals, predict, the R bridge, `@formula`, an ADEMP
multi-replicate recovery, tutorial and README, `delta_gengamma`, and the
mixture names on the same scorecard row.

## Rose

Not signed. This is a draft. The parameterisation and the experimental
exports are a recommendation, recorded in
`docs/dev-log/decisions/2026-12-06-gengamma-prentice.md`.
