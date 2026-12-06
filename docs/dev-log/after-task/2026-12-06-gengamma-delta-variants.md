# After task: poisson-link delta gengamma and the remaining delta variants

## Goal

Pin poisson-link `delta_gengamma`, `delta_gamma_mix`, `delta_lognormal_mix`
(standard and poisson-link), and `delta_truncated_nbinom1/2` as
REFERENCE-FORMULA. gllvmTMB does not evaluate these densities. Keep the
new functions unexported.

## Implemented

Unexported, in `src/families/gengamma_delta_variants.jl` (included from
`src/families/gengamma.jl`):

- `_gengamma_poisson_link_delta_logpdf`,
  `_gengamma_poisson_link_delta_loglik`,
  `_fit_gengamma_poisson_link_delta_independent`
- `_delta_mix_obs_logpdf`, `_delta_mix_loglik`, `_fit_delta_mix_independent`
  for `:gamma` and `:lognormal`
- `_delta_lognormal_mix_poisson_link_logpdf` and
  `_fit_delta_lognormal_mix_poisson_link`
- `_delta_trunc_nbinom_logpdf`, `_delta_trunc_nbinom_loglik`,
  `_fit_delta_trunc_nbinom_independent` for `:nbinom1` and `:nbinom2`

No new export. `fit_gllvm` still throws on `gengamma()`. The R generator
`test/parity/fixtures/gengamma/generate_gengamma_delta_variants.R` does
not call gllvmTMB. Provenance is `PROVENANCE-delta-variants`.

## Local checks

Julia 1.10.10, R 4.3.3, BLAS
`/usr/lib/x86_64-linux-gnu/blas/libblas.so.3.12.0`, LAPACK
`/usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3.12.0`, one BLAS thread,
at most four Julia threads. Distributions 0.25.136, Optim 1.13.3,
SpecialFunctions 2.9.2, ForwardDiff 0.10.39.

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4 julia --project=. --startup-file=no -e 'include("test/test_gengamma_parity.jl")'`

644 passed, 0 failed, 0 errored. The earlier gengamma testsets are inside
that count (508 of the 644).

Neighbor `include("test/test_issue_721_link_docs.jl")`: 7 passed, 0 failed.

Full `Pkg.test` was not run.

Comparator `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`. Every asserted coefficient
and log-likelihood met it. The largest asserted coefficient gaps are
poisson-link gengamma 6.489e-6, standard delta mixture 1.961e-5,
poisson-link lognormal mixture 3.882e-6, and delta-truncated NB 8.708e-7.

## Not done

K>1, a Laplace marginal, standard errors, `fit_gllvm`, `@formula`, the R
bridge, ADEMP, tutorials, and the scorecard CSV on
`claude/parity-scorecard-1202`. `delta_gamma` and `delta_lognormal`
without a mixture, including their poisson-link types, are different
constructors and are not in this slice. Rose has not signed this draft.
