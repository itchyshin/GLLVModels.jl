# After Task: drop tau from the SPDELatentFit parameter count

## Goal
Apply decision Q-F15-4 (G8): count only parameters the likelihood can separate, matching gllvmTMB.

## Implemented
`_nparams(::SPDELatentFit)` is now `p + rr_theta_len(p, K) + 1 + ndisp` (beta, loadings, kappa, dispersion). tau is not counted because the likelihood is invariant under (Lambda, tau) to (c Lambda, c tau). aic is 2 lower and bic log(n) lower.

## Mathematical Contract
No likelihood change. Only the parameter count used by dof, aic and bic.

## Files Changed
- `src/spde_latent_postfit.jl`: the count and its comment.
- `test/test_spde_latent_postfit.jl:140`: `+ 2` to `+ 1` (the one pinned assertion).
- `news/spde-nparams-1215.md`, this report.

## Tests Added
None new; the moved assertion fails on main (8 == 7) and passes here.

## Benchmark Numbers
N/A.

## R-Parity Verdict
gllvmTMB maps log_tau_spde off for spatial_latent (R/fit-multi.R:7472), so tau is not in its count. No R fit was run for this row.

## JET / Allocs / Aqua Verdicts
Aqua (test_quality.jl) exit 0 on 1.12.6. JET and Allocs not run.

## Checks Run
Eight nearby test files exit 0 on Julia 1.12.6 and 1.13.4. Full suite queued.

## Consistency Audit
confint_spde_latent and issue 1228 are untouched.
