# After Task: miss_column_coef IID Gaussian slice

## 1. Goal

Add the missing `column_coef` coefficient table, matching gllvmTMB's column
names and values on a fitted Gaussian IID model, and parse the four source
markers that do not yet have a Julia fitter.

## 2. Implemented

`column_coef(formula)` parses `:(0 + x | trait)` and `:(1 + x || trait)`.
`fit_gaussian_column_coef` maximises the Gaussian marginal likelihood with
shared fixed effects and response-column coefficients, full (`|`) or diagonal
(`||`). `column_coef(fit)` returns `term`, `Estimate`, `Std.Err`, `status`.
`extract_Sigma(fit; level=:column_coef)` returns `Sigma`, `R`, `part`
(`:dep` / `:indep`), `basis`, an IID `source`, `rho=nothing`,
`rho_status="not_applicable"`, and `K_rho=nothing`.

`phylo_coef`, `animal_coef`, `kernel_coef`, and `spatial_coef` parse the same
bars and the same source arguments as gllvmTMB. The fitter refuses them.
They are not the estimand of `fit_phylo_dep_gllvm`, `fit_animal_dep_gllvm`,
`fit_kernel_dep_gllvm`, `fit_spatial_dep_gllvm`, or `fit_phylo_latent_gllvm`.

## 3a. Decisions and Rejected Alternatives

- The R marker returns `invisible(NULL)`. The coefficient table in R is
  `summary(fit)$fixef`. Julia uses a second `column_coef` method on the fit
  so the export named in the scorecard row is the table. Shinichi decides;
  recorded as DECISIONS (rec) on the PR.
- There is no `API_STABLE` / `API_EXPERIMENTAL` list. The new exports are
  proposed as experimental. No list was invented in this slice.
- The four non-IID markers are not aliased onto existing dependence fitters.

## 4. Files Touched

- `src/column_coef.jl`, `src/GLLVModels.jl`
- `test/auto/test_column_coef_parity.jl`
- `test/fixtures/column_coef/` (R generator, design, estimates, PROVENANCE)
- `docs/src/api.md`, `docs/src/tutorial.md`, `news/column-coef-1649.md`
- `docs/dev-log/check-log.md`, `AGENTS.md`, this report

## 5. Checks Run

Julia 1.10.10. `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4`.

```
julia --project=. -e 'include("test/auto/test_column_coef_parity.jl"); include("test/auto/test_news_fragments.jl")'
```

`column_coef R parity (miss_column_coef)`: 138 passed, 0 failed, 0 errored, 21.5s.
`news fragments`: 13 passed, 0 failed.

Pin versus gllvmTMB 0.9.1 `1763c294b874ef2eb55dac73383d157d5200b7f5`, R 4.3.3,
TMB 1.9.10, `TMB::openmp(1)`, ML: overall `max_abs=6.12776794306491e-8`,
`max_rel=7.91449242639651e-7`. Per-quantity max abs: Sigma `6.13e-8`,
Estimate `2.24e-8`, sigma_eps `2.14e-8`, Std.Err `2.58e-9`, logLik `1.49e-12`.

Full `test/runtests.jl`, `Pkg.test()` (Aqua/JET), and Documenter were not run.
No API-stability test exists.

## 6. Tests of the Tests

The new test compares Estimate, Std.Err, Sigma, sigma_eps, and logLik to a
committed gllvmTMB fixture under the scorecard comparator, and it checks
malformed bars, missing sources, a non-Gaussian family, and a zero predictor
that sits in the fixed-effect column space.

## 7a. Issue Ledger

No issue was opened or commented on. Scorecard row `miss_column_coef` stays
on PR #1649 for Claude A to rescore. This slice does not edit that branch.

## 8. Stale-wording

README has no `column_coef` claim. The tutorial and API page describe the
IID fit and say the other four sources are parsed and not fitted. CLAUDE.md
was left unchanged (maintainer-gated beyond a phase snapshot; the snapshot
is in AGENTS.md).

## 9. Remaining

Phylogenetic, animal, kernel, and spatial coefficient likelihoods; estimated
`rho`; wiring into `@formula` / `gllvm()`; REML; species-specific fixed
effects; confidence intervals beyond the fixed-effect observed-information
standard error. Full suite and Documenter not run.

## 10. Rose verdict

Rose verdict: PASS WITH NOTES — IID Gaussian pin meets the scorecard
comparator, including standard errors. The four non-IID sources are not
fitted. Full suite, Aqua, JET, and Documenter were not run. Draft; Shinichi
decides the naming and the experimental classification.
