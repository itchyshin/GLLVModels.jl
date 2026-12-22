# A second restart for partly collapsed phylogenetic Gaussian fits

## 1. Goal

PR #2067 repaired `fit_gaussian_gllvm(...; has_phy_unique = true)` fits whose phylogenetic standard deviations all collapsed to zero. One wrong fit remained on the lane's 60 datasets: 19.29 log-likelihood units below gllvmTMB and reported as converged. Repair it without making ordinary fits slower and without lowering the log-likelihood of any fit. Refs #2067, #1649.

## 2. Implemented

After the sign flips, `_fit_gaussian_gllvm_exact` builds one more start in closed form. The trait means of `y - Xβ₀` go to `σ_phy`, divided by the scale `v` of one draw with covariance `Σ_phy` (`v .* (Σ_phy \ v) = 1`). A PPCA of the centred residual gives `Λ_B` and `σ_eps`. The fitter restarts from that start only when its negative log-likelihood is already below the optimum in hand by more than `1e-8`, the margin the sign flips already use. An accepted restart is followed by the sign flips once more.

The restart from #2067 (all `|ρ_phy|` below `1e-3`, raw trait means) is unchanged, line for line. The new restart is recorded as a `:phy_saddle_escape` stage, the label #2067 introduced. One internal helper is new, `_phy_unique_mean_scale`. Nothing is exported and no argument or default changes.

Base `2567fb2e5379dd6478a13c83291462991e26bfc3`. Implementation, test and news fragment `1171b1d1553795bf51b403e9189ea3e624f09909`.

## 3a. Decisions and Rejected Alternatives

The lane candidate (`e183fe79e`) always restarts once from a centred start. Measured against the base, it made the p = 4 fits 1.65 and 1.52 times slower in total (median per fit 1.84 and 1.59), raised iterations 1.52 times over 2403 datasets, and ended below the base on four of them (by 0.12 to 4.08 units). Rejected.

A tested restart that replaced the #2067 restart ended below the base on three to four datasets, by up to 145 units, because the raw-mean start sometimes reaches a better mode. Rejected. Keeping the #2067 restart as it is and adding the tested restart cannot end below the base: the new stage is accepted only when it lowers the negative log-likelihood, and every later stage must lower it again.

The scale `v` matters. With the marginal standard deviation in its place, the tested restart improved 11 of 52 benchmark fits; with `v` it improved 14.

Assumption made during implementation: a fit is "healthy" when the base reports `converged = true`. The numbers below are also given without that filter.

## 4. Files Touched

- `src/fit.jl`
- `test/auto/test_phy_unique_restart.jl`
- `news/phy-unique-restart-2067.md`
- `docs/dev-log/check-log.md`
- This receipt

## 5. Checks Run

All compute ran on Totoro with Julia 1.13.1, one Julia thread per process, at most six processes.

The new test file passed 23 of 23 assertions. 36 test files passed 4353 assertions with 0 failures and 5 broken or skipped markers that predate this change: 34 phylogenetic and Gaussian fit files, `test_optimizer_selection.jl` and `auto/test_news_fragments.jl`. `test_bootstrap_decisions.jl` first stopped on a missing `StableRNGs` in the package environment and passed 120 of 120 in an environment built from `test/Project.toml`. `test_quality.jl` (Aqua and JET) passed 11 of 11.

Sweep of 2403 generated datasets (p = 3 to 8, n = 20 to 200, one or two latent factors, equal-correlation and tree covariances, with and without covariates, 328 with `has_diag`), each fitted on the base and on the new source:

- lower than the base by more than `1e-3`: 0. By more than `1e-6`: 0. Most negative difference: 0.0.
- higher than the base by more than `1e-6`: 35, by 0.32 to 80.39 units (median 2.12). The base had reported `converged = true` for 32 of the 35.
- identical log-likelihood and identical optimiser record: 2368.
- converged fits: 2264 before, 2264 after. Two fits went from true to false (both `has_diag`, both now 30 to 40 units higher and stopped by the 500-iteration cap) and two from false to true.
- total iterations ratio 1.010.

gllvmTMB 0.9.3 against Julia on the lane's 60 datasets, log-likelihood tolerance `1e-6 + 1e-6 * max(|R|, |Julia|)`: base 59 of 60, new source 60 of 60. The repaired dataset: R `-10.542108817`, base `-29.831913364`, new `-10.542108801`, difference `1.66e-08` against a tolerance of `1.15e-05`.

On 34 further datasets gllvmTMB was run with `n_init = 1` and `n_init = 10`. Against the better R fit the new source is within tolerance on 27, higher on 3 and lower on 4. The base is within tolerance on 9, higher on 2 and lower on 23. Of the four lower ones, two are unchanged from the base (one by 1.98 units, one by 0.004 with `has_diag`) and two are `has_diag` fits stopped by the iteration cap (short by 0.00015 and 0.0019).

Cost on 60 ordinary fits, fastest of four runs (two for p = 20), new source over base:

| p | n | time ratio | iterations ratio | restarts in 10 fits |
|---|---|---|---|---|
| 4 | 50 | 0.98 | 1.00 | 0 |
| 4 | 200 | 1.06 | 1.00 | 0 |
| 10 | 50 | 1.01 | 1.02 | 2 |
| 10 | 200 | 1.02 | 1.04 | 5 |
| 20 | 50 | 1.05 | 1.04 | 5 |
| 20 | 200 | 1.05 | 1.04 | 5 |

All 60: time 1.05, iterations 1.04. The 43 fits with no restart have the same iteration counts in both builds and a total time ratio of 1.01. The 17 restarted fits ended 0.92 to 18.4 units higher; the base had reported all 17 as converged.

## 6. Tests of the Tests

On the base source the new file gave 15 passed, 3 failed and 1 error. The three failures are in the repaired-fit testset: the log-likelihood is 19.29 away from gllvmTMB against a tolerance of `3.08e-05`, the smallest `|σ_phy|` is 0.007 where the test requires more than 0.2, and no accepted restart stage exists. The error is the missing helper. The shift testset and the no-restart testset pass on the base as well. They guard the new path and do not tell the two sources apart.

## 7a. Issue Ledger

Refs #2067 and #1649. Neither is closed by this change. The lane owner decides on the pull request.

## 8. Consistency Audit

The news fragment, the code comment and this receipt describe the same trigger and the same stage label. The `fit_gaussian_gllvm` docstring does not describe restarts and was not edited. The phase snapshot in `AGENTS.md` was not updated.

## 9. What Did Not Go Smoothly

Three designs were built and measured before the final one. Each of them ended below the base on a few datasets, which only the 2403-dataset sweep showed. A process-name pattern in a remote stop command matched its own shell and delayed one batch. One test file needed the test environment.

## 10. Known Residuals

The tested restart does not find a better mode when the closed-form start is not already below the optimum in hand. One lane dataset (six traits, 200 sites, shared intercept) stays 1.98 units below the best gllvmTMB fit, as on the base. The #2067 restart still starts from raw trait means. With `λ_init` supplied by the caller, `β₀` is zero and the start uses raw `y`. `has_diag` fits remain weakly identified and often stop at the iteration cap. The full suite, Julia 1.10 and 1.12, the Documenter build, the pinned gllvmTMB 0.9.0 and the Rose audit were not run.

The `Σ_phy` keyword of `extract_Omega` and the unused `bound` and `hit_bound` code in `_derived_bisect_side` came in with #2067 and are left as they are.

## 11. Team Learning

Test a restart start before paying for it: one likelihood evaluation separates fits that need a restart from fits that do not. Check a restart rule on a few thousand datasets against the base, not on the failing dataset alone. Sign-pattern modes are common in these fits from eight traits up, in R with one start as well: R with `n_init = 1` was below R with `n_init = 10` on 20 of the 34 datasets.

Memory receipt: read the lane evidence in `p2.md` and the repository's `AGENTS.md`. Golden Set: outside this slice.

## 12. Cross-Product Coverage

Covered: Gaussian exact fits with `has_phy_unique`, one or two latent factors, with and without `X`, with and without `has_diag`, equal-correlation and tree covariances, p from 3 to 20. The slice does NOT cover `K = 0`, `K_phy > 0`, `K_W > 0`, missing responses, the EM and SQUAREM routes, the formula front end, non-Gaussian families, interval methods on restarted fits beyond the existing test files, or Julia versions other than 1.13.1.
