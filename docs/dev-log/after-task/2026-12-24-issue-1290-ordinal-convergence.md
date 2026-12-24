# After Task: Align three ordinal routes with the shared convergence rule

## Goal

Make the shared-cutpoint, per-trait-covariate and phylo `X_lv` ordinal routes report `converged` only at an interior optimum, checked by gradient and Hessian, with bound and Heywood fits kept off that flag.

## Implemented

On `origin/main` at `205532c08`, the three routes were not fully aligned. Shared-cutpoint and phylo `X_lv` already required a gradient test on top of `Optim.converged`. Per-trait-covariate still copied `_fit_verdict(res)`, which is `Optim.converged` plus the sentinel screen. None of the three used the interior Hessian / bound / Heywood rule.

The three routes now take a finite-difference gradient and Hessian of the Laplace objective and pass that evidence through `_fit_convergence`. ForwardDiff is not used: on these Laplace objectives it returns a zero gradient and a zero Hessian. `converged` is true only when the shared status is `:converged`. Unobserved categories, collapsed cutpoints, phylo `sigma2_phy` at zero, and runaway (Heywood) loadings are recorded as boundary evidence, so those fits report `converged = false`. Public `OrdinalFit` and `OrdinalPerTraitCovFit` fields are unchanged. The phylo named tuple keeps its previous fields and adds `status`.

## Mathematical Contract

The ordinal Laplace marginal is unchanged. Only the post-fit convergence verdict changed: an interior optimum needs a finished optimiser, a relative finite-difference gradient at most `g_tol`, a positive-definite finite-difference Hessian, and no bound or Heywood evidence.

## Files Changed

- `src/families/ordinal.jl`
- `src/phylo_ordinal_xlv.jl`
- `test/auto/test_issue_1290_ordinal_convergence.jl`
- `news/ordinal-interior-convergence-1290.md`
- `docs/dev-log/after-task/2026-12-24-issue-1290-ordinal-convergence.md`

## Tests Added

`test/auto/test_issue_1290_ordinal_convergence.jl`: 35 assertions. They fail on the previous verdict for the covariate `g_tol = 1e-14` stop, the 40×25 Heywood covariate fit, the shared-cutpoint unobserved-category fit, and the phylo `sigma2_phy` bound; they also check an interior control on each public route and that the public struct fields are unchanged.

## Benchmark Numbers

N/A — no hot-path change to the Laplace objective. Each verdict now adds one finite-difference gradient and Hessian at the fitted point.

## R-Parity Verdict

Parity: N/A — change does not touch the parity surface.

## JET / Allocs / Aqua Verdicts

- JET: not run — verdict helpers only
- Allocs: not run — verdict helpers only
- Aqua: not run — no export or dependency change

## Checks Run

Julia 1.10.14, `OPENBLAS_NUM_THREADS=1`:

- `test/auto/test_issue_1290_ordinal_convergence.jl`: 35 pass, 0 fail, 0 error
- `test/test_ordinal_gradient_gate.jl`: 11 pass, 0 fail, 0 error
- `test/test_ordinal_fit.jl`: 10 pass, 0 fail, 0 error
- `test/auto/test_fit_convergence.jl`: 14 pass, 0 fail, 0 error
- `test/auto/test_news_fragments.jl`: 1948 pass, 0 fail, 0 error
- `test/test_ordinal_level_check.jl`: 46 pass, 0 fail, 0 error
- `test/test_ordinal_postfit_eltype.jl`: 62 pass, 0 fail, 0 error
- `test/auto/test_ordinal_ncat_keyword_1215.jl`: 21 pass, 0 fail, 0 error
- `test/auto/test_ordinal_cov_scale_1214.jl`: 37 pass, 0 fail, 0 error
- `test/test_second_order_ordinal_pertrait_ci.jl`: 26 pass, 0 fail, 0 error, 1 broken
- `test/test_phylo_ordinal_xlv.jl`: 37 pass, 0 fail, 0 error
- `test/test_ordinal_x_identity.jl`: 21 pass, 0 fail, 0 error
- `test/auto/test_ordinal_confint_missing_1214.jl`: 25 pass, 0 fail, 0 error
- `test/auto/test_ordinal_residuals_xlv_1215.jl`: 31 pass, 0 fail, 0 error
- `test/test_ordinal_logit_twin.jl`: 29 pass, 0 fail, 0 error
- `test/auto/test_ordinal_wald_empty_category_1841.jl`: 13 pass, 0 fail, 0 error

Full `Pkg.test()` was not run.

## Consistency Audit

Issue #1290 asked for the shared interior rule on the three named routes. `fit_ordinal_gllvm_pertrait` (no covariates) still uses the earlier gradient gate from #1273 and was left unchanged.

## GitHub Issue Maintenance

No issue comment. Draft PR requested by the task.

## What Did Not Go Smoothly

ForwardDiff through the ordinal Laplace code returns zeros, so the shared `_fit_objective_verdict` helper cannot be reused as-is. The verdict uses the finite-difference helpers instead.

## Team Learning

A family whose Laplace objective is invisible to ForwardDiff needs an explicit finite-difference verdict, or every fit is classified `:degenerate`.

## Remaining Risks

- Finite-difference Hessians add cost at the end of every fit on these three routes.
- `fit_ordinal_gllvm_pertrait` without covariates is outside this issue's three routes and still uses the gradient-only gate.

## Known Limitations

The public fit structs still expose only the Boolean `converged` flag. Bound and Heywood fits are distinguished internally by `_fit_convergence` status; the phylo named tuple also returns `status`.

## Next Command

`OPENBLAS_NUM_THREADS=1 julia --project=. -e 'using Test; include("test/auto/test_issue_1290_ordinal_convergence.jl")'`

## Rose Verdict

Rose verdict: PASS WITH NOTES — targeted ordinal and convergence tests passed; full `Pkg.test()` was not run; per-trait ordinal without covariates is outside the three named routes.
