# refs #935: grouped Wald Hessians from exact gradients

The NB1, Beta, Gamma, BetaBinomial and Tweedie grouped Wald adapters now carry an
exact gradient of the negative log-likelihood, so the Wald Hessian differences
that gradient (`_grad_fd_hessian`, 2m gradient calls) instead of the O(m²)
objective Hessian (`_fd_hessian`). NB2 grouped adapters already had that
gradient from #552. The NB2 covariate gradient builds a `ForwardDiff.GradientConfig`
for each call and rethrows `InterruptException`. Fitted log-likelihoods on the
timing design are unchanged.

## What changed

- `NB1`, `BetaBinom` and `TweedieED` store dispersion as `Real`, so a ForwardDiff
  dual can sit on the marker. Public constructors still store `Float64`.
- `_nb1_grouped_cov_negll_grad`, `_beta_grouped_cov_negll_grad`,
  `_gamma_grouped_cov_negll_grad`, `_bb_grouped_cov_negll_grad` and
  `_tweedie_grouped_negll_grad` solve the objective's own site modes at the
  primal point, then differentiate the implicit one-Newton-step Laplace.
- Beta-binomial Dual score/weight uses analytic logit derivatives of
  `_bb_shift`, including the Stirling branch. The Float64 nested-ForwardDiff
  path is unchanged.
- Tweedie Dual `log a(y, φ, p)` uses the same climb-and-expand support as the
  Float64 kernel, with the series derivative assembled from digamma. The
  Float64 0-alloc kernel is unchanged.
- `_cov_ad_ok(::NB1)` stays `false`, so the shared NB1 covariate fitter keeps
  finite differences. Grouped fitters for NB1, Beta, Gamma, BetaBinomial and
  Tweedie stay on `autodiff = :finite`. Non-default links, and a no-covariate
  offset that is not `p×n`, still use `_fd_hessian`.

## Checks

Targeted tests, `OPENBLAS_NUM_THREADS=1`, Julia 1.10.14:

| file | result |
| --- | --- |
| `test/auto/test_issue_935_nb2_grouped_hessian.jl` | 91 pass |
| `test/test_nb_grouped_wald_speed_552.jl` | 24 pass |
| `test/test_tweedie_speed.jl` | 6 pass |
| `test/test_grouped_hessian_consistency.jl` | 23 pass |
| `test/test_nb1.jl` | 34 pass |
| `test/test_beta_binomial.jl` | 9 pass |
| `test/test_beta_binomial_phi_continuity_872.jl` | 41 pass |
| `test/test_grouped_dispersion_tweedie_nb1.jl` | 25 pass |
| `test/test_grouped_dispersion_beta_gamma.jl` | 24 pass |
| `test/test_second_order_tweedie_grouped_ci.jl` | 18 pass, 1 skip (`GLLVM_PARITY_TESTS`) |
| `test/test_nb_cov_two_starts.jl` | 18 pass |
| `test/test_aghq_tweedie.jl` | 35 pass |

The new tests compare the gradient Hessian with `_fd_hessian` at relative
tolerance 1e-4 and the Wald standard errors at 1e-3, matching #552. They also
check that the NB2 covariate gradient matches a finite difference of its
objective. Full `Pkg.test()` was not run.

## Timing

Simulated p = 12, n = 70, K = 1, one OpenBLAS thread, after a warm-up fit.
Same seed and design before and after.

| route | before | after |
| --- | --- | --- |
| NB2 covariate fit, `starts = :both` | 2.611 s, logLik −1653.4578771876722 | 2.317 s, same logLik |
| NB2 covariate Wald | 5.51 s | 5.214 s |
| Beta grouped Wald | 4.903 s | 0.658 s |
| NB1 grouped Wald | 5.954 s | 0.489 s |
| Gamma grouped Wald | 3.234 s | 0.443 s |
| BetaBinomial grouped Wald | 5.808 s | 0.615 s |
| Tweedie grouped Wald | 5.689 s | 0.812 s |

Warm `_fd_hessian` before versus warm `_grad_fd_hessian` after: Beta 4.744 → 0.360 s,
NB1 6.089 → 0.371 s, Gamma 3.573 → 0.227 s, BetaBinomial 5.652 → 0.543 s,
Tweedie 5.508 → 0.669 s.

## Remaining

The wide-table NB2 fit cost in the 13 Nov 2026 issue comment is still the
ForwardDiff gradient over about `4p` parameters. This change does not alter
chunk size or optimiser stages, because those can move estimates. Non-log /
non-logit links and non-`p×n` offsets remain on `_fd_hessian`, as on the NB2
adapters.

Rose verdict: PASS WITH NOTES — targeted tests and Hessian agreement hold;
full suite and R bridge timing were not run; wide NB2 fit speed is still open.
