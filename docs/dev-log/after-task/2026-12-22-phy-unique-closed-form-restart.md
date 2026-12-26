# A second restart for partly collapsed phylogenetic Gaussian fits

## 1. Goal

PR #2067 repaired `fit_gaussian_gllvm(...; has_phy_unique = true)` fits whose phylogenetic standard deviations all collapsed to zero. One wrong fit remained on the lane's 60 datasets: 19.29 log-likelihood units below gllvmTMB and reported as converged. Repair it without making ordinary fits slower and without lowering the log-likelihood of any fit. Refs #2067, #1649.

## 2. Implemented

After the sign flips, `_fit_gaussian_gllvm_exact` builds one more start in closed form. The trait means of `y - Xβ₀` go to `σ_phy`, divided by the scale `v` of one draw with covariance `Σ_phy` (`v .* (Σ_phy \ v) = 1`). A PPCA of the centred residual gives `Λ_B` and `σ_eps`. The fitter restarts from that start only when its negative log-likelihood is already below the optimum in hand by more than `1e-8`, the margin the sign flips already use. An accepted restart is followed by the sign flips once more.

The restart from #2067 (all `|ρ_phy|` below `1e-3`, raw trait means) is unchanged, line for line. The new restart is recorded as a `:phy_saddle_escape` stage, the label #2067 introduced. One internal helper is new, `_phy_unique_mean_scale`. Nothing is exported and no argument or default changes.

Base `2567fb2e5379dd6478a13c83291462991e26bfc3`. Implementation, test and news fragment `1171b1d1553795bf51b403e9189ea3e624f09909`. Changes after an independent review `b221e8e404b977049f9f5a951fb9c1ca950b7c00`.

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

On 34 further datasets, chosen and not random (23 of them are among the 35 that the restart changed), gllvmTMB was run with `n_init = 1` and `n_init = 10`. Against the better R fit the new source is within tolerance on 27, higher on 3 and lower on 4. The base is within tolerance on 9, higher on 2 and lower on 23. Of the four lower ones, two are unchanged from the base (one by 1.98 units, one by 0.004 with `has_diag`) and two are `has_diag` fits stopped by the iteration cap (short by 0.00015 and 0.0019).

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

### After the review

The numbers above were measured on `1171b1d15`, before the review. The review found that `_phy_unique_mean_scale` did not reach its defining equation at high correlation (off by 0.19 at r = 0.9 with 20 rows). The helper now solves for `1 ./ v`, and the checks were repeated on that source, with four Julia threads per process:

- The new test file has 36 assertions. All 36 pass, with and without `--check-bounds=yes`.
- The 2403 datasets again: none below the base (most negative difference 0.0), the same 35 higher, by 0.32 to 80.39 units (median 2.12), total iterations ratio 1.009. Three `has_diag` fits differ from the first version by more than `1e-6`: one is 0.0243 lower (it now converges, where it used to stop at the iteration cap), two are 0.0008 higher and 0.0001 lower and still stop at the cap. All three stay 30 to 40 units above the base. Against the better gllvmTMB fit the first is short by 0.0245 and the second by 0.0011. Converged fits: 2264 before, 2265 after (one true to false, two false to true).
- 16979 further small datasets (3 to 6 traits, 8 to 30 sites), 10433 of them from designs that give `Σ_phy` negative entries: none below the base, 327 higher, none different from the first version to ten digits.
- The 60 cost fits again, base and new source side by side: time ratio 1.01 (cells 0.98 to 1.03), iterations ratio 1.03 (cells 1.00 to 1.04). 16 fits end higher, by 2.03 to 18.4 units. The first version raised 17: one fit (p = 20, n = 50) no longer passes the one-evaluation test and stays at the base value, 0.92 below the first version.
- 103 test files, which include every file in `test/` and `test/auto/` that calls the fitter: 10145 assertions pass, 1 fails, 6 are broken markers. The failure is a gradient check in `test_sparse_phy_grad.jl` that does not call the fitter. The same check fails on the base with the same value (0.0249 against `1e-6`). The file is opt-in in `runtests.jl` (`GLLVM_SPARSE_PHY_GRAD_TESTS=1`), so a default run does not show it.

### After the second review

A second reviewer found that a wrong `Λ_B` offset with `has_diag = true` passed the test file, because no fixture used `has_diag`. The file now has a data block for it (3 traits, 12 sites, shared intercept, gllvmTMB 0.9.3 value -33.2781864907 with `n_init` 1 and 10). The base source and the planted fault both stop at -38.5188. The news now gives two counts in place of "common" and says that `X_lv` fits are not restarted.

The branch was then merged with `a16996a22` (main `b88dd16ff` plus open batches H, I and J) as `53829b16f`. `src/fit.jl` is the same as before the merge. On the merged tree:

- The new file passes 39 of 39 on Julia 1.13.1 and 1.10.14, with and without `--check-bounds=yes`. The planted fault gives 37 passed and 2 failed in all four. The tree without this change gives 20 passed, 13 failed and 1 error on both versions.
- The full suite on Trillium (Julia 1.13.0, `--check-bounds=yes`) has only the five failures that main also has.
- The 2403 datasets again: none below the base, the same 35 higher.

The option left open in section 10 was measured: the same new start, always run and kept only when it is better.

| | tested restart (this branch) | always restart |
|---|---|---|
| 2403 datasets: higher than the base by more than `1e-3` | 35 | 143 |
| 2403 datasets: lower than the base | 0 | 0 |
| 240 datasets with 10 to 20 traits: below the better gllvmTMB fit | 48 | 33 |
| 60 cost fits, iterations over the base | 1.03 | 1.09 |

Always restarting took 1.04 times as long as the tested restart over the 60 cost fits: 1.43 and 1.38 with 4 traits (about 4 ms per fit at n = 50 and 20 ms at n = 200), 1.04 to 1.11 with 10 or 20. It was not adopted here; the owner decides.

## 6. Tests of the Tests

On the base source the new file gave 15 passed, 3 failed and 1 error. The three failures are in the repaired-fit testset: the log-likelihood is 19.29 away from gllvmTMB against a tolerance of `3.08e-05`, the smallest `|σ_phy|` is 0.007 where the test requires more than 0.2, and no accepted restart stage exists. The error is the missing helper. The shift testset and the no-restart testset pass on the base as well. They do not tell the two sources apart. The review added a fixture with a shared intercept (4 traits, 14 sites, gllvmTMB reference). It fails on the base and catches five planted faults that the first version of the file missed: raw trait means, an uncentred PPCA, the marginal SD as the scale, the absolute value of the means, and a wrong `Λ_B` offset when `X` is present. A second fixture (3 traits, 12 sites, a `Σ_phy` with negative entries, gllvmTMB reference) fails when the sign flips after the restart are removed: the fit then stops 1.40 units lower. In the search for it the flips mattered on 12 of 10433 datasets from designs that give `Σ_phy` negative entries and on 0 of 6546 from designs without. The file now has 36 assertions. The base source gives 19 passed, 11 failed and 1 error, and each of ten planted faults makes the file fail.

## 7a. Issue Ledger

Refs #2067 and #1649. Neither is closed by this change. The lane owner decides on the pull request.

## 8. Consistency Audit

The news fragment, the code comment and this receipt describe the same trigger and the same stage label. The `fit_gaussian_gllvm` docstring does not describe restarts and was not edited. The phase snapshot in `AGENTS.md` was not updated.

## 9. What Did Not Go Smoothly

Three designs were built and measured before the final one. Each of them ended below the base on a few datasets, which only the 2403-dataset sweep showed. A process-name pattern in a remote stop command matched its own shell and delayed one batch. One test file needed the test environment.

## 10. Known Residuals

The tested restart does not find a better mode when the closed-form start is not already below the optimum in hand. On the 2403 datasets the rejected candidate, which always restarts, ended higher than the first version by more than 1e-3 on 103. The scale helper converges slowly when `Σ_phy` is nearly singular with negative entries (two rows at r = -0.999: off by 1.3), so the start is approximate there; it is still tested before use. In the review, 2 of 25 unselected datasets stayed below the better gllvmTMB fit (by 0.57 and 0.007), as on the base. One lane dataset (six traits, 200 sites, shared intercept) stays 1.98 units below the best gllvmTMB fit, as on the base. The #2067 restart still starts from raw trait means. With `λ_init` supplied by the caller, `β₀` is zero and the start uses raw `y`. `has_diag` fits remain weakly identified and often stop at the iteration cap. The Documenter build, the pinned gllvmTMB 0.9.0 and the Rose audit were not run. No test covers a restart that ends no better than the fit in hand and must be rejected.

The `Σ_phy` keyword of `extract_Omega` and the unused `bound` and `hit_bound` code in `_derived_bisect_side` came in with #2067 and are left as they are.

## 11. Team Learning

Test a restart start before paying for it: one likelihood evaluation separates fits that need a restart from fits that do not. Check a restart rule on a few thousand datasets against the base, not on the failing dataset alone. R with one start also stops at lower modes: `n_init = 1` was below `n_init = 10` on 20 of the 34 chosen datasets.

Memory receipt: read the lane evidence in `p2.md` and the repository's `AGENTS.md`. Golden Set: outside this slice.

## 12. Cross-Product Coverage

Covered: Gaussian exact fits with `has_phy_unique`, one or two latent factors, with and without `X`, with and without `has_diag`, equal-correlation and tree covariances, p from 3 to 20. The review sweep adds `K_phy = 1` and `K_W = 1` (log-likelihood against the base only). The slice does NOT cover missing responses, the EM and SQUAREM routes, the formula front end, non-Gaussian families, or interval methods on restarted fits, beyond the existing test files.

## 13. Addition, 25 December 2026

Shinichi chose the other rule of section 5 (item 4 of the 23 December sheet): the new start is always run and kept only when it is better. `src/fit.jl`, the test and the news now say so. The table in section 5 was measured before the stop rule of #1632 and without the per-site mode search of #2133; it should be measured again if #2133 lands.

Measured again after the join with the mode search (same day, `claude/join-items-20261225`; the design is in `2026-12-25-join-items-4-5-15-23.md`): on 1728 simulated fits the always-run start ended at the same log-likelihood as the conditional one in every fit, because the mode search already reaches those modes, and the fits took 1.5 times as long.
