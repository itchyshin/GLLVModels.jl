# After Task: non-Gaussian phylo scale boundary (#1645)

## Goal

A non-Gaussian phylogenetic fit that stalls at a phylogenetic scale of about
0 must not report `converged = true`. The Gaussian path's scale-relative rule
(`‖Λ_phy‖ < 1e-6 * scale`, #1634) is not on `origin/main`. Apply the same
tolerance to the scale these routes actually store.

## Implemented

`_nongauss_phylo_variance_at_boundary` flags
`σ²_phy < 1e-6 * max(1, mean of squares of the intercepts)` (the loading
matrix, for ordinal `X_lv`). `_nongauss_phylo_loading_at_boundary` flags
`‖Λ‖ < 1e-6 * max(1, rms residual SD)` on `fit_phylo_latent_gllvm`, whose
`σ²_phy` is fixed at 1.

The gate keeps the route's own pre-boundary flag. A non-finite objective is
`:degenerate`. A point the route did not already accept is `:not_converged`.
Only an accepted point on the phylogenetic scale becomes `:boundary`, with
`boundary_params = ["σ²_phy"]` (latent: `stopping_reason = :boundary`).
`converged` is then false. `pd_hessian` stays false because curvature is not
re-measured. `_fit_convergence` is not called: that helper forces a
Hessian test and would reclassify interior fits.

`PhyloGLMFit` gains `convergence::FitConvergence`. The previous eight-argument
constructor still builds and fills an unavailable record. The six
`_fit_phylo_*_xlv` returns gain `convergence`. Binomial, NB, and Gamma set
`stop_reason = :boundary` only in that case, so
`converged == (stop_reason === :converged)` still holds. No export and no
keyword default changes.

## Mathematical Contract

The Laplace marginal, the augmented precision, the packing, and the
parameterisation are unchanged. The only change is the label on a point the
optimiser already returned when that point sits on the phylogenetic scale.
An interior optimum keeps the flag it had.

## Files Changed

- `src/fit_verdict.jl` — scale rule and `FitConvergence` builder
- `src/phylo_glm.jl` — `PhyloGLMFit.convergence`, fitter gate, show text
- `src/phylo_{poisson,binomial,gamma,nb,beta,ordinal}_xlv.jl` — point-fit gate
- `src/phylo_latent.jl` — loading gate after the rounding floor
- `test/auto/test_nongauss_phylo_boundary_1645.jl` — new regression
- `test/test_phylo_glm_families.jl`, `test/test_phylo_{poisson,gamma,ordinal}_xlv.jl`,
  `test/test_phylo_xlv_verdict.jl` — boundary contract where the fitted scale is about 0
- `docs/src/tutorial.md`, `news/nongauss-phylo-boundary-1645.md`
- `docs/dev-log/check-log.md`, this report, AGENTS.md phase snapshot

## Tests Added

`test/auto/test_nongauss_phylo_boundary_1645.jl` (40 assertions).

The issue repro on origin/main `4654f43dc`, before this change:
`fit_phylo_glm` on the issue Newick, `MersenneTwister(1)`, `Poisson(3)`,
returned `converged=true`, `σ²_phy=2.765648528619701e-13`, and
`PhyloGLMFit` had no `convergence` field. The new test requires
`converged = false`, `status = :boundary`, and `boundary_params == ["σ²_phy"]`.

Contract updates, not tolerance changes. Each of these fits had already
stopped with the optimiser's own flag true and a phylogenetic variance below
the threshold:

- `test/test_phylo_glm_families.jl` test (5): `σ²_phy = 1.029e-12`
- Poisson `X_lv` canary: `σ²_phy = 8.36e-308`
- Gamma `X_lv` canary: `σ²_phy = 8.40e-308`
- Ordinal `X_lv` canary: `σ²_phy = 1.60e-7`

The Beta `X_lv` canary stayed interior (`σ²_phy = 0.218`, `converged = true`).

## Benchmark Numbers

N/A. The check runs once after the optimiser returns. The marginal is not
recomputed.

## R-Parity Verdict

No gllvmTMB cell was re-run. The label matches the shared rule in #1645
(converged only at an interior optimum). Likelihood values are unchanged.

## JET / Allocs / Aqua Verdicts

- JET: not run
- Allocs: not run
- Aqua: not run (exports and `Project.toml` unchanged)

## Checks Run

Julia 1.10.14, `JULIA_NUM_THREADS=1`.

- `test/auto/test_nongauss_phylo_boundary_1645.jl`: 40 passed, 0 failed, 8.5s
- `test/test_phylo_glm.jl`: 6 passed, 0 failed, 7.8s
- `test/test_phylo_glm_families.jl`: 21 passed, 0 failed, 1 broken
  (pre-existing `@test_skip`), 8.0s
- `test/auto/test_news_fragments.jl`: 37 passed, 0 failed
- `test/test_phylo_xlv_verdict.jl`: 72 passed, 0 failed
- `test/test_phylo_binomial_xlv.jl`: 20 passed, 0 failed (canary off)
- `test/test_phylo_nb_xlv.jl`: 19 passed, 0 failed (canary off)
- `test/test_phylo_poisson_xlv.jl`: 38 passed, 0 failed
- `test/test_phylo_beta_xlv.jl`: 44 passed, 0 failed
- `test/test_phylo_gamma_xlv.jl`: 39 passed, 0 failed
- `test/test_phylo_ordinal_xlv.jl`: 39 passed, 0 failed
- `test/test_phylo_latent_rounding_floor.jl`: 23 passed, 0 failed, 15.4s
- `test/test_fit_verdict_gradient.jl`: 17 passed, 0 failed (neighbor)

Full `Pkg.test()` / `test/runtests.jl` was not run.

## Consistency Audit

Tutorial phylogenetic section states the boundary label. `fit_phylo_glm` and
`fit_phylo_latent_gllvm` docstrings state the rule. No new export. Keyword
defaults of `fit_phylo_glm` are unchanged (`σ²_phy_init=1.0`, `iterations=300`).
`Project.toml` stays `0.3.0`. News fragment `news/nongauss-phylo-boundary-1645.md`
passes the fragment lint.

## GitHub Issue Maintenance

No issue comment. The draft PR title starts with `refs #1645`.

## What Did Not Go Smoothly

`_gaussian_lambda_phy_at_boundary` lives only on unmerged PR #1634, so this
tree cannot call it. The non-Gaussian routes store `σ²_phy` or a loading,
not `Λ_phy`. The 1e-6 factor is the same; the comparison is on that stored
scale.

`test/test_phylo_latent_rounding_floor.jl` needs `StableRNGs` from the test
environment. It was run with that package on `LOAD_PATH` from a temp env.
`test/Project.toml` was not edited.

## Known Limitations

`pd_hessian` on these records is false because the Hessian was not evaluated.
Gaussian `fit_phylo_gaussian` is out of scope (single-trait path, not the
#1634 GLLVM rule). The Poisson `X_lv` constrained-profile tolerance `1e-8`
is unchanged.

## Next Command

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Rose Verdict

Rose verdict: PASS WITH NOTES — focused phylo and boundary tests pass, and
the issue repro on `origin/main` `4654f43dc` reported `converged=true` at
`σ²_phy ≈ 2.77e-13`. The full suite, JET, Aqua, and a fresh gllvmTMB cell
were not run. Curvature is not part of this gate.
