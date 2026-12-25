# After Task: SPDE-latent Gamma/Beta joint dispersion (refs #1227)

## Goal

Make `fit_spde_latent_gllvm` jointly estimate one shared Gamma shape and one shared Beta precision, report that value in `dispersion`, and ignore the family-marker payload. Leave `fit_phylo_glm` and `fit_coevolution_glm` on the origin/main shared-helper contract.

## Implemented

Shared helpers `_spde_disp_len`, `_spde_make_family`, `_spde_disp_init`, and `_spde_disp_value` stay as on `origin/main`: Gamma and Beta have dispersion-block length 0, so `fit_phylo_glm` and `fit_coevolution_glm` keep the family-marker payload fixed.

`fit_spde_latent_gllvm` uses SPDE-latent helpers `_spde_latent_disp_len`, `_spde_latent_make_family`, `_spde_latent_disp_init`, and `_spde_latent_disp_value`. Those treat `Gamma` and `Beta` like `Normal` and `NegativeBinomial`: one log-scale dispersion coordinate is packed, estimated, and reported. Starts match the non-spatial fitters (`log 2` for Gamma shape, `log 10` for Beta precision). SPDE-latent post-fit rebuild and `confint_spde_latent` use the same latent helpers so the estimated shape or precision is reconstructed.

## Mathematical Contract

Gamma observations use shape `α` with mean `μ = exp(η)` (`Var = μ²/α`). Beta observations use precision `φ` with mean `μ = logistic(η)` (`Var = μ(1-μ)/(1+φ)`). The SPDE-latent route estimates one shared `α` or `φ` on the log scale. gllvmTMB estimates one per trait, so spatial log-likelihoods need not match R exactly.

## Files Changed

- `src/spde_latent.jl`
- `src/spde_latent_postfit.jl`
- `src/confint_family.jl`
- `test/test_spde_latent_disp_len.jl`
- `test/auto/test_issue_1227_spde_gamma_beta_disp.jl`
- `docs/dev-log/after-task/2026-12-24-issue-1227-spde-gamma-beta-disp.md`

## Tests Added

`test/auto/test_issue_1227_spde_gamma_beta_disp.jl` checks SPDE-latent Gamma/Beta estimation, that the shared helpers still keep Gamma/Beta at length 0, post-fit `getLV`, and that Poisson still reports `NaN`.

`test/test_spde_latent_disp_len.jl` keeps `_spde_disp_len(Gamma) == 0` and `_spde_disp_len(Beta) == 0`, and asserts `_spde_latent_disp_len(Gamma) == 1` and `_spde_latent_disp_len(Beta) == 1`.

## Benchmark Numbers

N/A — no hot-path kernel change beyond one extra outer coordinate for Gamma and Beta on the SPDE-latent route.

## R-Parity Verdict

Parity: N/A — change does not touch the Gaussian parity surface. One shared spatial dispersion is intentional and is not claimed to match R's per-trait Gamma/Beta dispersions.

## JET / Allocs / Aqua Verdicts

- JET: not run
- Allocs: not run
- Aqua: not run

## Checks Run

Reproduction on `origin/main` `205532c08`, Julia 1.10.14, `OPENBLAS_NUM_THREADS=1`:

- spatial Gamma(1): loglik -564.254, converged true, dispersion NaN
- spatial Gamma(4): loglik -444.533, converged true, dispersion NaN
- spatial Beta(1): loglik -144.052, converged true, dispersion NaN
- spatial Beta(8): loglik 153.76, converged true, dispersion NaN

After the change, same data:

- spatial Gamma(1) and Gamma(4): loglik -442.777, dispersion 3.522320928074644
- spatial Beta(1) and Beta(8): loglik 153.763, dispersion 7.9563867713792344

Targeted tests after scoping Gamma/Beta estimation to the SPDE-latent helpers (`OPENBLAS_NUM_THREADS=1`, Julia 1.10.14): **97 passed, 0 failed, 0 errored, 1 broken** (`@test_skip` in `test_phylo_glm_families.jl`).

- `test/test_spde_latent_disp_len.jl`: 12
- `test/auto/test_issue_1227_spde_gamma_beta_disp.jl`: 41
- `test/test_phylo_glm.jl`: 6
- `test/test_phylo_glm_families.jl`: 18 pass, 1 broken
- `test/test_coevolution_glm.jl`: 14
- `test/test_coevolution_glm_765.jl`: 6

A smoke fit confirmed `fit_phylo_glm` and `fit_coevolution_glm` still report `dispersion = NaN` for Gamma and Beta, and Gamma(1) vs Gamma(4) still give different log-likelihoods. Full `Pkg.test()` was not run.

## Consistency Audit

Docstrings of `SPDELatentFit` and `fit_spde_latent_gllvm` state that Gamma shape and Beta precision are jointly estimated on the SPDE-latent route. `src/coevolution_glm.jl` and `src/phylo_glm.jl` match `origin/main`. `docs/dev-log/check-log.md` and `AGENTS.md` were left unchanged by instruction.

## GitHub Issue Maintenance

refs #1227. No issue comment posted.

## What Did Not Go Smoothly

The first implementation changed the shared helpers, which also changed `fit_phylo_glm` and `fit_coevolution_glm`. The follow-up scopes Gamma/Beta estimation to the SPDE-latent helpers.

## Team Learning

`_spde_disp_*` is shared by phylo and coevolution GLM. SPDE-latent Gamma/Beta estimation needs its own helpers.

## Remaining Risks

- One shared Gamma shape / Beta precision, not one per trait.
- Full `Pkg.test()` is not claimed; targeted tests are the verification used here.

## Known Limitations

Other Laplace families admitted by `fit_spde_latent_gllvm` (NB1, Tweedie, and similar) still keep the dispersion of the family object. `fit_phylo_glm` and `fit_coevolution_glm` still keep Gamma shape and Beta precision fixed at the family-marker payload.

## Next Command

`OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no -e 'using Test; include("test/auto/test_issue_1227_spde_gamma_beta_disp.jl")'`

## Rose Verdict

Rose verdict: PASS WITH NOTES — targeted tests pass and the issue reproducer now estimates dispersion on the SPDE-latent route only; full suite, JET, and Aqua are not claimed.
