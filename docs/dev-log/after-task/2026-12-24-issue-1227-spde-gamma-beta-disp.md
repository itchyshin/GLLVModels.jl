# After Task: SPDE-latent Gamma/Beta joint dispersion (refs #1227)

## Goal

Make `fit_spde_latent_gllvm` jointly estimate one shared Gamma shape and one shared Beta precision, report that value in `dispersion`, and ignore the family-marker payload.

## Implemented

`_spde_disp_len`, `_spde_make_family`, `_spde_disp_init`, and `_spde_disp_value` now treat `Gamma` and `Beta` like `Normal` and `NegativeBinomial`: one log-scale dispersion coordinate is packed, estimated, and reported. Starts match the non-spatial fitters (`log 2` for Gamma shape, `log 10` for Beta precision). The same plumbing is shared by `fit_phylo_glm` and `fit_coevolution_glm`.

## Mathematical Contract

Gamma observations use shape `α` with mean `μ = exp(η)` (`Var = μ²/α`). Beta observations use precision `φ` with mean `μ = logistic(η)` (`Var = μ(1-μ)/(1+φ)`). The SPDE-latent route estimates one shared `α` or `φ` on the log scale. gllvmTMB estimates one per trait, so spatial log-likelihoods need not match R exactly.

## Files Changed

- `src/spde_latent.jl`
- `src/spde_latent_postfit.jl`
- `src/coevolution_glm.jl`
- `test/test_spde_latent_disp_len.jl`
- `test/auto/test_issue_1227_spde_gamma_beta_disp.jl`
- `docs/dev-log/after-task/2026-12-24-issue-1227-spde-gamma-beta-disp.md`

## Tests Added

`test/auto/test_issue_1227_spde_gamma_beta_disp.jl` (32 assertions). The new tests fail on unfixed `origin/main` because `dispersion` is `NaN` and Gamma/Beta markers with different payloads give different log-likelihoods. They also check plumbing, post-fit `getLV`, and that Poisson still reports `NaN`.

`test/test_spde_latent_disp_len.jl` now expects `_spde_disp_len(Gamma) == 1` and `_spde_disp_len(Beta) == 1`.

## Benchmark Numbers

N/A — no hot-path kernel change beyond one extra outer coordinate for Gamma and Beta.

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

Targeted SPDE + new tests: 522 passed, 0 failed, 0 errored. Full `Pkg.test()` was started and then stopped on instruction; it is not a verification result for this change.

## Consistency Audit

Docstrings of `SPDELatentFit` and `fit_spde_latent_gllvm` now state that Gamma shape and Beta precision are jointly estimated. `docs/dev-log/check-log.md` and `AGENTS.md` were left unchanged by instruction.

## GitHub Issue Maintenance

refs #1227. No issue comment posted.

## What Did Not Go Smoothly

A previous docs-only change on this issue recorded the old fixed-shape behaviour. This change estimates the dispersion instead.

## Team Learning

Shared dispersion helpers also drive phylo and coevolution GLM routes; a Gamma/Beta length change there is part of the same contract.

## Remaining Risks

- One shared Gamma shape / Beta precision, not one per trait.
- Full `Pkg.test()` was started and then stopped on instruction; targeted SPDE tests were the verification used here.

## Known Limitations

Other Laplace families admitted by `fit_spde_latent_gllvm` (NB1, Tweedie, and similar) still keep the dispersion of the family object.

## Next Command

`OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no -e 'using Test; include("test/auto/test_issue_1227_spde_gamma_beta_disp.jl")'`

## Rose Verdict

Rose verdict: PASS WITH NOTES — targeted tests pass and the issue reproducer now estimates dispersion; full suite, JET, and Aqua are not claimed.
