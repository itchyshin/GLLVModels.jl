# After Task: remaining post-fit generics for issue 1149

Date: 2026-12-24. Refs #1149.

## Goal

Add the post-fit generics that issue 1149 still found as `MethodError` on
`origin/main`, so `aic` / `bic` / `loglikelihood` / `residuals` and the related
Wald tables match the "all families" claim in `docs/src/gllvmtmb-parity.md`.

## Implemented

Earlier slices already landed information criteria for `OrderedBetaFit`,
`QuadraticFit` and `MixedFamilyFit`, and residuals for the grouped, row-effect,
beta-binomial and mixed fits. This change covers the remaining MethodErrors:

- `QuadraticFit`: `coef`, `deviance`, `residuals`, Wald `stderror` / `coeftable`.
- `MixedFamilyFit`: `coef`, `deviance`, `fitted`, Wald `confint` / `vcov` /
  `stderror` / `coeftable`.
- `COMPoissonFit` and `GaussianPerVarFit`: `residuals` and Wald tables.
- Covariate-grouped residuals for `NBGroupedCovFit`, `BetaGroupedCovFit`,
  `GammaGroupedCovFit`, `OrdinalPerTraitCovFit` and `ZIPCovFit`. `(fit, Y)`
  asks for the design `X`; `(fit, Y, X)` computes.
- `GllvmSpeciesCovFit`: `confint` / `stderror` / `coeftable` through the
  existing `confint_speciescov` entry, which needs `X`.

`simulate` stays a documented non-gap. `getResidualCov` stays Gaussian-only.

## Mathematical Contract

Dunn–Smyth residuals use the same `_ds_z` map as the other families. COM-Poisson
uses the series CDF and moments at the fitted rate and `ν`, because `λ` is not
the mean except at `ν = 1`. Per-species Gaussian residuals are `(Y − μ) / φ_t`.
Mixed-family `dof` is `p + (pK − K(K−1)/2) + n_disp`.

## Files Changed

- `src/families/remaining_postfit_1149.jl`
- `src/confint_family.jl`
- `src/GLLVModels.jl`
- `test/auto/test_issue_1149_missing_postfit_generics.jl`
- `docs/dev-log/after-task/2026-12-24-issue-1149-missing-postfit-generics.md`

## Tests Added

`test/auto/test_issue_1149_missing_postfit_generics.jl` (auto-discovered). The
new methods were MethodErrors on `origin/main`. Independent checks: quadratic
Pearson formula, Gaussian per-species residual formula, beta grouped-cov Pearson
formula, and `(fit, Y)` refusals that ask for `X`.

## Benchmark Numbers

N/A — no hot-path change.

## R-Parity Verdict

Parity: N/A — change does not touch the parity surface.

## JET / Allocs / Aqua Verdicts

- JET: not run — post-fit wrappers, not a hot path.
- Allocs: not run — no inner-loop change.
- Aqua: not run in this slice; no `Project.toml` or export change.

## Checks Run

Targeted, `OPENBLAS_NUM_THREADS=1`, Julia 1.10.14:

- `test/auto/test_issue_1149_missing_postfit_generics.jl`: 65 passed, 0 failed, 0 errored
- existing 1149 auto files: 21 + 37 + 63 + 64 + 57 passed, 0 failed

Full `Pkg.test()` was started and then stopped at the maintainer's request;
targeted post-fit tests above are the verification for this slice.
`julia --project=. test/runtests.jl` was not used as the core run here because
the project environment does not include test-only `StableRNGs`.

## Consistency Audit

`docs/src/gllvmtmb-parity.md` already lists residuals and aic/bic for all
families. No README or API rename.

## GitHub Issue Maintenance

Refs #1149. No issue comment posted.

## What Did Not Go Smoothly

Keyword methods cannot be distinguished from a kwargs-only method of the same
positional signature; the first package load failed on method overwrite until
those pairs were merged.

## Team Learning

Covariate post-fit methods should add the `(fit, Y; X=...)` form in the same
slice as `(fit, Y, X)`, matching `GllvmCovFit`.

## Remaining Risks

- Wald standard errors for the newly wired CI adapters are observed-information
  intervals, not a coverage certificate.
- COM-Poisson Dunn–Smyth residuals use a truncated series CDF, the same cap as
  `compoisson_logz`.
- Ordinal covariate residuals inherit the existing Heywood-case warning on
  poorly identified ordinal fits.

## Known Limitations

- `simulate` is still not universal, as the issue records.
- `getResidualCov` remains Gaussian-only.
- Bootstrap is not supported on the new Mixed / COM-Poisson / GaussianPerVar
  CI adapters.

## Next Command

`OPENBLAS_NUM_THREADS=1 julia --project=. test/auto/test_issue_1149_missing_postfit_generics.jl`

## Rose Verdict

Rose verdict: PASS WITH NOTES — remaining gaps are the documented simulate and
getResidualCov exceptions; full `Pkg.test()` was not completed.
