# After task: gengamma delta, mixture, and K=1 quadrature

## Goal

Extend the gengamma first slice with a standard delta (hurdle) density and
independent-trait fit, two-component gamma / lognormal / NB2 mixtures, and
a K=1 Gauss–Hermite marginal. Pin each against a base-R reference formula.
gllvmTMB does not evaluate these densities.

## Implemented

Unexported, in `src/families/gengamma_extensions.jl` (included from
`src/families/gengamma.jl`):

- `_gengamma_delta_logpdf`, `_gengamma_delta_loglik`,
  `_fit_gengamma_delta_independent`
- `_mix2_obs_logpdf`, `_mix2_loglik`, `_fit_mix2_independent` for
  `:gamma`, `:lognormal`, `:nbinom2`
- `_gh_normal_rule`, `_gengamma_marginal_loglik_gh`, `_fit_gengamma_lv_gh`
  (21-node probabilists' Gauss–Hermite, forward-mode BFGS)

No new export. `fit_gllvm` still throws on `gengamma()`. Fixtures and the
R generator are under `test/parity/fixtures/gengamma/`. The generator does
not call gllvmTMB.

## Local checks

Julia 1.10.10, R 4.3.3, BLAS
`/usr/lib/x86_64-linux-gnu/blas/libblas.so.3.12.0`, LAPACK
`/usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3.12.0`, one BLAS thread,
at most four Julia threads. Distributions 0.25.136, Optim 1.13.3,
SpecialFunctions 2.9.2, ForwardDiff 0.10.39.

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4 julia --project=. --startup-file=no -e 'include("test/test_gengamma_parity.jl")'`

508 passed, 0 failed, 0 errored. The first-slice testsets are inside that
count (382 of the 508).

Neighbor `include("test/test_issue_721_link_docs.jl")`: 7 passed, 0 failed.

Full `Pkg.test` was not run. JET and Aqua were not run.

Comparator `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`.

| Quantity | max abs | max rel | asserted |
| --- | --- | --- | --- |
| Delta density grid | 3.775e-14 | 2.580e-14 | yes |
| Delta grid vs log(1-π) / dgamma / dlnorm | 1.776e-14 | | yes |
| Delta loglik at the shared true parameters | 2.842e-14 | 1.844e-16 | yes |
| Delta loglik at R's fitted parameters | 2.842e-14 | 1.915e-16 | yes |
| Delta fitted loglik | 1.637e-11 | 1.103e-13 | yes |
| Delta coefficients (ηz, ηc, σ, Q) | 7.030e-7 | 6.583e-7 | yes |
| Gauss–Hermite nodes | 0 | 0 | yes |
| Mixture density grid | 8.882e-16 | 2.596e-16 | yes |
| Mixture loglik at shared parameters | 5.684e-14 | | yes |
| Asserted mixture coefficients (gamma and lognormal full vector; NB2 scale and mixture mean) | 3.117e-6 | 2.300e-6 | yes |
| NB2 mixture loglik | 5.945e-6 | | yes |
| K=1 marginal at the true parameters | 0 | 0 | yes |
| K=1 reduction Q=σ vs `dgamma` | 2.842e-14 | | yes |
| K=1 marginal at R's coefficients | 0 | 0 | yes |
| K=1 fitted loglik | 0.0512 | 6.166e-4 | no |
| K=1 fitted coefficients | 0.784 | 0.0798 | no |

NB2 component gaps that are not asserted: μ abs 1.347e-3, p abs 0.789,
log_ratio abs 4.553. Julia `converged` is false on that fit. The two
mixture means both sit at about 2.750.

The K=1 Julia fit stopped at iteration 46 after a NaN gradient
(`converged` false). Its loglik is -83.0657 against R's -83.11696, so
Julia's point has the higher likelihood, and the coefficient gap is
mostly in Q.

## Left undone

Poisson-link delta, `delta_*_mix`, `delta_truncated_nbinom1/2`, K>1,
Laplace, standard errors, `fit_gllvm` wiring, `@formula`, the R bridge,
ADEMP, tutorials. NB2 component coefficients and the K=1 fitted
coefficient vector are not pinned.

## Rose

Rose verdict: PASS WITH NOTES — the delta fit, the separated mixture
fits, and the K=1 quadrature at a shared parameter vector meet the
scorecard comparator; the NB2 collapse and the K=1 coefficient ridge are
reported and not asserted. No public API change.
