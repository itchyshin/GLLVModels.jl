# After-task: gengamma latent Laplace, K=2, SEs, NB2 separated mixture (2026-12-07)

Draft PR #1670, row `miss_family_gengamma` (refs #1649). Status stays
PARTIAL. Every new pin is REFERENCE-FORMULA.

## Done

- `src/families/gengamma_latent.jl` (unexported): analytic η-derivatives,
  Laplace marginal, tensor Gauss–Hermite for `K >= 1`, a Laplace fitter with an
  optional fixed `Q`, a Richardson finite-difference Hessian, Wald SEs.
- Generator `test/parity/fixtures/gengamma/generate_gengamma_latent.R`, seeds
  20261213, 20261214, 20261215. Fixtures `gengamma_lat_*.csv`, `PROVENANCE-latent`.
- Tests appended to `test/test_gengamma_parity.jl` (124 new assertions). No existing pin changed.

## Evidence (comparator `|a-b| <= 1e-6 + 1e-4 max(|a|,|b|)`)

- Marginals at shared parameters (Laplace K=1, K=2, GH K=1, K=2): max abs 2.274e-13.
- Fixed-Q fits, loglik, β, Λ, σ (K=1 and K=2): max abs 9.140e-8, max rel 7.019e-7.
- SEs, K=1 fixed-Q Laplace: shared θ max rel 9.85e-9; own fit max rel 1.03e-7.
- SEs, K=0 (AD vs R central differences): max abs 7.111e-8.
- Free-Q K=1: loglik abs 2.26e-8; β, Λ, σ max abs 1.863e-5 (rel 6.45e-5). Q not asserted (max abs 1.474e-4).
- NB2 separated mixture, all four parameters and loglik: max abs 2.083e-5, rel 4.44e-6.

## Not done

K > 2, a public fitter, `fit_gllvm` routing, SEs on the natural scale, profile
or bootstrap intervals, ADEMP recovery, tutorials. The collapsed n = 80 NB2
sample and the free-Q ridge in Q remain unpinned. Rose has not signed.
