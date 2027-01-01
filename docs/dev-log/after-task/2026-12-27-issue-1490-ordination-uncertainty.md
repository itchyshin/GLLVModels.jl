# After Task: Gaussian GllvmFit bootstrap route for ordination_uncertainty

## Goal

Make `ordination_uncertainty(fit::GllvmFit, Y; n_boot, rng)` succeed with the same bootstrap return type and kwargs as the non-Gaussian families (issue #1490).

## Implemented

The default Gaussian call still returns the closed-form conditional covariance (`scores`, `se`, `cov`, `level = :unit`, `parm_uncertainty`). Passing `n_boot` or `rng` now runs the same conditional parametric bootstrap used by Poisson and the other scalar-mean families: resample Normal noise at the fitted means with the fitted residual SDs, recompute `getLV` under the frozen loadings, and return `(scores, se, lower, upper, level, n_boot)`.

## Mathematical Contract

Conditional bootstrap of site scores with fitted parameters held fixed, matching the existing non-Gaussian `ordination_uncertainty` estimand. Residual draws use `ψ_t = σ²_eps` or `σ²_eps + σ²_B[t] + σ²_W[t]` when `has_diag = true`.

## Files Changed

- `src/ordination_uncertainty.jl`
- `test/auto/test_issue_1490_ordination_uncertainty.jl`
- `test/test_ordination_uncertainty.jl`
- `docs/src/working-with-a-fit.md`

## Tests Added

`test/auto/test_issue_1490_ordination_uncertainty.jl`: 45 assertions. Covers the issue repro, reproducibility, `level`/`rotate` kwargs, refusals, `X`, and `has_diag`. The tests fail on unmodified main because the issue call is a `MethodError`.

## Benchmark Numbers

N/A — no hot-path likelihood change.

## R-Parity Verdict

Parity: N/A — change does not touch the parity surface. Default Gaussian closed-form path is unchanged.

## JET / Allocs / Aqua Verdicts

- JET: not run — targeted tests only
- Allocs: not run
- Aqua: not run

## Checks Run

```
OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no test/auto/test_issue_1490_ordination_uncertainty.jl
# 24 + 13 + 8 = 45 pass

OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no test/test_ordination_uncertainty.jl
# 16 + 20 + 1932 + 12 = 1980 pass

OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no test/test_ordination_uncertainty_seed_1484.jl
# 9 pass

OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no test/test_cov_1125y13_ordination_uncertainty.jl
# 10 pass

OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no test/auto/test_test_file_assignment.jl
# 2739 + 45 = 2784 pass
```

## Consistency Audit

Docstring and `docs/src/working-with-a-fit.md` now describe the Gaussian bootstrap kwargs. Default closed-form wording is unchanged.

## GitHub Issue Maintenance

Issue #1490 stays open. This PR uses `refs #1490` only.

## What Did Not Go Smoothly

Main already had a closed-form `GllvmFit` method. The remaining gap was the issue repro kwargs `n_boot` and `rng`.

## Team Learning

Keep the Gaussian closed-form default and add the bootstrap kwargs as a second route, rather than replacing the gllvmTMB-matching covariance.

## Remaining Risks

- Bootstrap and closed-form routes return different NamedTuples, selected by kwargs.
- Gaussian bootstrap SEs are conditional on fitted parameters; they are not the closed-form `parm_uncertainty` SEs.

## Known Limitations

Masked/offset/AGHQ, `X_lv`, `K_W`, and phylogenetic Gaussian fits are still refused on both routes.

## Next Command

`OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no test/auto/test_issue_1490_ordination_uncertainty.jl`

## Rose Verdict

Rose verdict: PASS WITH NOTES — targeted tests passed; full `Pkg.test()`, Documenter, JET, and Aqua were not run.
