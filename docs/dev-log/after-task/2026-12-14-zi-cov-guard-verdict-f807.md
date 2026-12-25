# After Task: covariate ZIP and ZINB fits at the Laplace guard

## Goal

Report a covariate ZIP or ZINB fit that is stalled at the Laplace breakdown guard as `converged = false`, as the no-covariate fitters do.

## Implemented

In `src/families/twopart.jl`: `_zi_min_site_eigen` takes an optional `offsetz` (the structural-zero covariate term enters the observed weight at a zero count); the no-offset path is unchanged. New `_zi_cov_guard_verdict` applies the rule of #739 and #932 (smallest site precision eigenvalue below 1.1 × `ZI_LAPLACE_EIGMIN_FLOOR` under `hessian = :observed` gives `converged = false` and a warning). `fit_zip_gllvm_cov` and `fit_zinb_gllvm_cov` call it after their η-cap verdict. Two docstrings are corrected: the ZIP one still said both curvature selectors give the same objective, the ZINB one said the fitter does not flag such a fit.

## Mathematical Contract

None changed. Estimates and `loglik` are untouched; only the `converged` flag of a guard-stalled fit moves, from true to false.

## Files Changed

- `src/families/twopart.jl`
- `test/test_zinb_cov_iterations.jl`
- `news/zi-cov-guard-verdict-f807.md`

## Tests Added

One testset in `test/test_zinb_cov_iterations.jl` on fixed data (5 traits, 50 sites, one covariate). The smallest site eigenvalue is recomputed in the test without the package helper. On main `fit_zip_gllvm_cov` returns `converged = true` with that eigenvalue at 0.1 (4 of 7 checks fail, including the ZINB one). On the branch: 7 of 7 pass. In a 40-draw simulation of the same design on main, 24 covariate ZIP fits were reported converged at the floor (eigenvalue 0.1000 to 0.1023).

## Benchmark Numbers

None. No fit path gained work that scales with the data beyond an O(p n) input scan.

## R-Parity Verdict

gllvmTMB's objective has no eigenvalue floor; on this surface it errors or reports non-convergence (the note above `ZI_LAPLACE_EIGMIN_FLOOR`). The flag now agrees with that outcome. No R run was made.

## JET / Allocs / Aqua Verdicts

Aqua runs inside the full `Pkg.test` (counts in the pull request body). JET and allocation checks were not run separately.

## Checks Run

Totoro, Julia 1.12.6, `--check-bounds=yes`, private depot. The new testset was run against `origin/main` a88b78d8f (fails) and against this branch (passes); numbers are in "Tests Added". Full `Pkg.test` on Julia 1.12.6 and 1.13.4 is reported in the pull request body.

## Consistency Audit

Found in a read of `src/families/twopart.jl`, `zi_twin.jl` and `beta_hurdle.jl` (lane f8-07-1214, 14 Dec 2026). Open issues and open pull requests were searched for the same defect; none covers it. `docs/dev-log/check-log.md` is not edited here: six sibling branches from the same audit would each append to the same lines.

## GitHub Issue Maintenance

No issue opened or closed.

## What Did Not Go Smoothly

Nothing.

## Team Learning

A guard that turns part of the surface into a sentinel needs its verdict check in every fitter that shares the objective, not only the one the guard was written for.

## Remaining Risks

Callers that read `converged` from the covariate fitters will see false on guard-stalled data where they saw true. That is the intended correction; it also changes which bootstrap or model-selection draws count as converged.

## Known Limitations

`fit_zib_gllvm_cov` has no observed weight and no guard, so it is not affected. The covariate fitters still have no restart from the Fisher optimum, unlike `fit_zip_gllvm`.

## Next Command

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Rose Verdict

Not reviewed by Rose. Draft pull request.

## Correction, 25 December 2026

Two statements above do not hold for the code as it landed (decision D-388, item 5). The covariate fitters now have the restart: a run that does not end converged and clear of the floor is run again from the `hessian = :fisher` optimum, and the end with the higher log-likelihood is kept. So the estimates and `loglik` of such a fit can change ("Mathematical Contract"), and the sentence on a missing restart ("Known Limitations") is out of date.
