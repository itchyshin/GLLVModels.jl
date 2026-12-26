# After Task: Gaussian profile_ci scale invariance (refs #2115)

## Goal

Make Gaussian `profile_ci` loading intervals independent of the units of `y`.

## Implemented

Constrained Gaussian profile refits no longer stop on a relative NLL change. A stop whose predicted log-likelihood gain is still above `1e-6` is continued in curvature-scaled coordinates. On the issue fixture, Wald-SE distances of the four named loading bounds now match across `y`, `1e-3 .* y` and `1e3 .* y`.

## Mathematical Contract

The profile interval is `{c : 2(ℓ̂ − ℓ_p(c)) ≤ χ²_1(level)}`. `ℓ_p(c)` is the constrained maximum of the Gaussian marginal log-likelihood. The predicted gain `g'|H|^{-1}g/2` is in log-likelihood units, so rescaling `y` does not change the stop.

## Files Changed

- `src/confint_profile.jl`
- `test/auto/test_profile_ci_scale_2115.jl`
- `news/profile-ci-scale-2115.md`
- `docs/src/confidence-intervals.md`
- `docs/dev-log/after-task/2026-12-24-profile-ci-scale-2115.md`

## Tests Added

`test/auto/test_profile_ci_scale_2115.jl`: 63 passed, 0 failed. The test failed on unmodified `main` (large-`y` bounds were 1.04–1.80 SE instead of 1.76–2.20 SE) and compares intervals across response scales.

## Benchmark Numbers

N/A — no hot-path likelihood change. Large-`y` refits may take extra scaled polish steps.

## R-Parity Verdict

Parity: N/A — change does not touch the Gaussian point likelihood or a pinned R profile oracle.

## JET / Allocs / Aqua Verdicts

- JET: not run — CI helpers only
- Allocs: not run
- Aqua: not run — no export or dependency change

## Checks Run

Julia 1.10.14, `OPENBLAS_NUM_THREADS=1`:

- Issue repro on `main` at `25433000f`: `1000 .* y` distances `1.58/1.63`, `1.80/1.79`, `1.50/1.04`, `1.99/1.08` vs unit-scale `1.82/2.14`, `2.02/1.97`, `1.76/2.20`, `2.06/1.91`
- After the fix, the same distances match across `1e-3`, `1.0` and `1e3` to about `1e-4` SE
- `julia --project=. test/auto/test_profile_ci_scale_2115.jl` → 63 pass, 0 fail
- `test/test_confint_profile.jl` → 8 + 12 pass, 0 fail
- `test/auto/test_profile_ci_scale_1214.jl` → 51 pass, 0 fail
- `test/auto/test_profile_sign_branch_1215.jl` → 19 pass, 0 fail
- `test/auto/test_profile_ci_variance_level_1213.jl` → 12 pass, 0 fail
- `test/test_profile_better_optimum.jl` → 2 + 1 + 1 pass, 0 fail
- `test/test_profile_failure_bounds.jl` → 4 pass, 0 fail
- `test/test_profile_rootfind.jl` → 9 pass, 0 fail
- `test/auto/test_tmbprofile_wrapper_intercepts_1214.jl` → 22 pass, 0 fail
- `test/test_cov_1125y8_confint_profile_names.jl` → 11 pass, 0 fail
- `test/test_profile_sigma_phy_identity.jl` → 7 pass, 0 fail
- `test/test_cov_1125y8_profile_internals.jl` → 21 pass, 0 fail
- `test/auto/test_news_fragments.jl` → 1948 pass, 0 fail

Full `Pkg.test()` was not run in this session.

## Consistency Audit

`rg "f_reltol|relative change of 1e-8|profile_g_tol" docs/src` found the profile-budget sentence in `docs/src/confidence-intervals.md`, which now notes the scale-free continuation.

## GitHub Issue Maintenance

No issue comment. The draft PR titles `refs #2115`.

## What Did Not Go Smoothly

Turning off `f_reltol` alone repaired the issue scales `1e-3`, `1.0` and `1e3`, but `1e6 .* y` still collapsed because a raw `g_tol = 1e-4` is loose when loading gradients shrink with `y`. The predicted-gain continuation closes that remaining unit dependence.

## Team Learning

A profile refit needs a stop rule in log-likelihood units, matching the Gaussian fitter, whenever `y` can change units.

## Remaining Risks

- Full `Pkg.test()` and Documenter were not run here.
- Nearly degenerate fits that already returned `:profile` still do on the `n = 5`, `K = 2` fixture; a wider degenerate sweep was not run.
- Family-route profile refits (`_family_profile_refit`) are unchanged.

## Known Limitations

This change is the closed-form Gaussian `profile_ci` / `_profile_refit_with_fixed` path. Masked, offset and AGHQ Gaussian records still use the family profile route.

## Next Command

`julia --project=. -e 'using Pkg; Pkg.test()'`

## Rose Verdict

Rose verdict: PASS WITH NOTES — targeted profile tests passed; full suite and Documenter were not run in this session.
