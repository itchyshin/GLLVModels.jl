# After Task: G17-F1 observed Hessian in the missing-predictor Laplace determinant

## Goal

Make the mi() Laplace log-determinant use the observed response curvature, matching TMB's joint Hessian, for both the one-predictor path and the vector path.

## Implemented

`laplace_loglik_site_xs` and `laplace_loglik_site_mi` evaluated the Laplace determinant with the Fisher weight `W_F`. The mode and the implicit Newton step already used `W_obs = −∂²ℓ/∂η²`. Every determinant block now uses that observed weight at the converged mode: the latent block `Λ' W_obs Λ + I`, the cross block, and the missing-predictor block. Canonical links are unchanged because `W_obs == W_F` there. Beta's log-det weight is the dual-aware analytic observed curvature; its Newton weight stays the primal derivative. A negative observed weight is not clamped. If that makes the assembled precision fail a Cholesky check, the log-det returns `−Inf`.

## Mathematical Contract

The Laplace marginal is `ℓ(û) − ½ û' P û − ½ log det(H_obs)`, with `H_obs = P + B' diag(W_obs) B` and `W_obs = −∂²ℓ/∂η²` at the mode. TMB obtains this by differentiating the coded joint negative log-density (Kristensen et al. 2016). For Gamma with a log link, `W_obs = α y / μ` and `W_F = α`.

## Files Changed

- `src/missing_predictor_poisson.jl` — one-predictor observed and missing log-det blocks; PD guard; Beta log-det weight.
- `src/missing_predictor_multi.jl` — vector-path observed-predictor and missing-predictor log-det blocks.
- `test/test_missing_predictor_multi.jl` — G17-F1 regression and PD guard.
- `test/test_missing_predictor_dispersion.jl` — comment that described the old Fisher log-det.
- `docs/dev-log/check-log.md` — this run's tallies.
- `docs/dev-log/after-task/2026-12-12-g17-obs-hessian-laplace.md` — this report.

## Tests Added

Eleven assertions in two testsets.

- Gamma/log, one predictor, fixed parameters, observed `x`: package value versus `laplace_loglik_site(...; hessian=:observed)` plus the Gaussian density of `x`, and the same for `laplace_loglik_site_mi` with `q = 1`. Fails on unfixed source (gap −0.033106). Independent-calculation clause.
- Same design with `x` missing: package value versus a Newton Laplace whose log-det weight is a nested ForwardDiff `−∂²ℓ/∂η²`, for both the scalar and `q = 1` APIs. Fails on unfixed source (gap +0.001807). Independent-calculation clause.
- Both fixtures assert the observed and Fisher determinants differ by more than `1e-3`, and the missing-predictor observed Laplace matches 40-node Gauss–Hermite at `rtol = 4e-2`.
- `_xs_laplace_logdet` keeps a negative weight when the precision is still positive definite, and returns `−Inf` when it is not. Boundary clause.

The four curvature comparisons failed on unfixed source (116 passed, 4 failed) and pass after the change.

## Benchmark Numbers

N/A — no hot-path change. The determinant is the same small dense factorisation with a different diagonal weight.

## R-Parity Verdict

Parity: the determinant weight is now the observed Hessian TMB differentiates. No paired `gllvmTMB` log-likelihood was run in this session. On the Gamma/log fixture the unfixed code matched the Fisher determinant (gap 0 and 1.8e-15) and missed the observed determinant by −0.03310632188353502 (observed predictor) and +0.0018067849509435518 (missing predictor). After the change those observed gaps are −3.68e-13 and +1.8e-15.

## JET / Allocs / Aqua Verdicts

- JET: not run.
- Allocs: not run.
- Aqua: not run. No `Project.toml`, export, or dependency change.

## Checks Run

Julia 1.10.10. `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1`.

Unfixed source, six `test/test_missing_predictor_*.jl` files: 112 passed, 0 failed, 0 errored, 0 broken (3m15.2s).

Unfixed source plus the new regression, same six files: 116 passed, 4 failed, 0 errored, 0 broken (3m18.7s). The failures are the four observed-curvature comparisons in `test_missing_predictor_multi.jl`.

After the change, same six files: 123 passed, 0 failed, 0 errored, 0 broken (3m15.9s). Per file: dispersion 15, fiml 69, multi 18, phylo 9, poisson 6, z 6.

`Pkg.test()` was not run.

## Consistency Audit

Searched `src/missing_predictor_poisson.jl` and `src/missing_predictor_multi.jl` for `log-det uses the Fisher`, `Fisher weight ⇒ logdet`, and `with W_F for`. No matches after the comment updates. README, CLAUDE.md, and `docs/PERF-plus-design.md` were not edited; they do not state the mi() determinant weight. `laplace_grad.jl`'s Gamma docstring still says the log-det uses the Fisher weight `α`; the function body was already switched to the observed weight on 2026-08-25. That docstring is pre-existing and outside this change.

## GitHub Issue Maintenance

No issue action. The task names audit finding G17-F1, not a GitHub issue number.

## What Did Not Go Smoothly

The first baseline runner resolved `include` relative to `/tmp` and then missed `StableRNGs`, which lives in the test environment rather than the package environment. The recorded tallies use a stacked load path (`Project.toml` plus a temp env that has `StableRNGs`) and absolute includes. `Pkg.instantiate` on the package project did not leave a `Project.toml` diff (`Manifest.toml` is gitignored).

## Team Learning

A Laplace kernel that was split into "observed step, Fisher determinant" has to move both pieces when the shared kernel's default curvature changes, or the sibling path keeps the old determinant silently.

## Remaining Risks

- Binomial probit and cloglog are not accepted by `_xs_supported`. This kernel still throws for them. The shared `laplace_loglik_site` path already uses the observed Hessian for those links.
- `Pkg.test()`, JET, Allocs, and Aqua were not run.
- The AGENTS.md phase snapshot was not edited.

## Known Limitations

The mi() fitter still accepts only Poisson/NB/Gamma + log and Binomial/Beta + logit. Within that set, non-canonical Gamma, NB2, and Beta determinants use `W_obs`. A negative observed weight that destroys positive definiteness yields `−Inf`, not a clamped weight and not a thrown factorisation.

## Next Command

none — the requested missing-predictor suite is green. A full `Pkg.test()` remains the CI check.

## Rose Verdict

Rose verdict: PASS WITH NOTES — Gamma/log one-predictor and q=1 determinants match the observed Hessian, the new test failed before the change, and probit/cloglog stay outside this kernel.
