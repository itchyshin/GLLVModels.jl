# A mode search for the phylogenetic scales of the Gaussian fit

## 1. Goal

After PR #2067 and its follow-up (a second restart, tested by one likelihood evaluation) `fit_gaussian_gllvm(...; has_phy_unique = true)` still ended below the better of two gllvmTMB fits on 48 of 240 data sets with 10 to 20 traits, by up to 5.66 log-likelihood units. Always restarting left 33 and, in the follow-up's measurement, took 1.38 to 1.43 times as long on fits with four traits. Work out why the likelihood has these local optima, derive a cheap rule that reaches the better mode far more often, and lower no fit. Refs #2067, #1649, #1179.

## 2. Implemented

The mathematics came first: `docs/dev-log/decisions/2026-12-22-phy-unique-modes.md`. All sites share one draw of the phylogenetic effect, so the `p` signed scales `σ_phy` are fitted to one `p`-vector, the trait means. In the strong-signal limit every sign pattern of the scales holds exactly one optimum (`2^(p-1)` different ones when `Σ_phy` links all traits, `2^(p-b)` when it has `b` blocks that are not linked, as every tree covariance without its root edge), and otherwise the likelihood along one scale is a double well whose stationary points are the roots of a cubic. For a tree covariance the best pattern gives each scale the sign of its trait mean, after fixed effects and site-factor scores are taken out. At a fixed site covariance the scales and the fixed effects enter the likelihood only through a function `g` of `p × p` matrices.

`src/phy_unique_modes.jl` (new, 469 lines) searches `g`. Starts are closed forms: the trait means divided by the scale of one draw, in the sign pattern of the means, one start for each sign pattern met when a fixed effect or a site-factor score is shifted. Each start is tried at 13 sizes. The descent moves one scale at a time to the global minimum along its coordinate, which crosses the barrier at zero, sets the fixed effects by generalised least squares, and is accelerated by a squared extrapolation. For a `Σ_phy` with negative entries more sign patterns of `Σ_phy` are tried, and signs are turned at the best point.

`_fit_gaussian_gllvm_exact` (`src/fit.jl`) calls the search after the restarts of #2067. The optimiser restarts only from a point that is already below the fitted optimum on the full likelihood by more than `1e-8`, the margin the other restarts use, and the restart is kept only when it ends lower. When the search finds nothing at the fitted site covariance it runs once more at a second one, the PPCA loadings of the within-site scatter. After an accepted restart the sign flips and the search run again, at most 5 times. An accepted restart is recorded as a `:phy_mode_search` stage. Nothing is exported and no argument or default changes.

Base `4f8d94fd3` (the follow-up branch merged with `a16996a22`, plus one documentation commit). Maths note `c56676c2b`, tests `1c6736d78`, source `4999caeab`. Two more fixtures, the news fragment and this note follow in later commits; `src/` is not changed after `4999caeab`.

## 3a. Decisions and Rejected Alternatives

Always restarting from the closed-form start (measured by the follow-up): 33 of the 240 fits stay below gllvmTMB, against 1 with the search. It pays a full optimiser run on every fit. Rejected.

Ranking the descents after two cycles and finishing only the three lowest made the search cheaper. On the 1500 fresh data sets it dropped a start that ends below the fit in two of them (gains 0.277 and 0.043). Removed: every descent now runs until a cycle gains less than the tolerance, or for 30 cycles.

Shifted starts for the first sign pattern of `Σ_phy` only: with the shifts for every pattern, four more fits moved (gains 0.556, 0.283, 3.752 and 3.191). Adopted for every pattern.

One site covariance only: two fresh data sets with six traits have a better mode that the search does not find at the fitted site covariance (gains 0.882 and 0.150); for the first, all 32 sign patterns at 13 sizes descend to the fit or to a worse point. The second site covariance finds both. It doubles the cost of the search for a fit that is not moved.

A restart from the runner-up of the search, and turns of two signs at once, were considered and not built.

Assumption made during the work: a fit is "healthy" when the base reports `converged = true`. Counts are given with and without that filter.

## 4. Files Touched

- `docs/dev-log/decisions/2026-12-22-phy-unique-modes.md` (new)
- `src/phy_unique_modes.jl` (new), `src/fit.jl`, `src/GLLVModels.jl` (one `include`)
- `test/auto/test_phy_unique_modes.jl` (new), `test/fixtures/phy_unique_modes/` (four CSV files)
- `news/phy-unique-mode-search-2067.md`
- `docs/dev-log/check-log.md`
- This receipt

## 5. Checks Run

All compute ran on Totoro with Julia 1.13.1. Fits used one Julia thread per process; the timing benchmark and the test suite used four. The base build and the new build always ran side by side on the same data, so both saw the same load. gllvmTMB 0.9.3 on R 4.6.1, the better of `n_init = 1` and `n_init = 10`. "Same" means within `1e-6 + 1e-6 * max(|a|, |b|)`.

The committed source is byte for byte the source that was measured (SHA-256 of the three files recorded before the runs).

| data sets | fits | higher than the base | lower | below gllvmTMB, base | below gllvmTMB, new | time, new over base |
|---|---|---|---|---|---|---|
| the 240 of the confirmation, 10 to 20 traits | 240 | 56 | 0 | 48 | 1 | 1.045 |
| fresh, 10 to 20 traits | 1200 | 230 | 0 | 162 | 0 | 1.023 |
| fresh, 5 to 8 traits | 300 | 35 | 0 | 28 | 0 | 0.977 |
| sweep of the follow-up, 3 to 8 traits | 2403 | 123 | 0 | not run | not run | 1.102 |
| small, 5 to 8 traits | 6000 | 667 | 0 | not run | not run | not side by side |
| other model shapes | 210 | 38 | 0 | not run | not run | 1.135 |
| 30 traits, 60 sites | 8 | 3 | 0 | not run | not run | 1.018 |

- The 240. Gains 0.0019 to 5.6588, median 1.3507. The one fit still below gllvmTMB is short by 0.5492. Against the best value known from any source (gllvmTMB, earlier variants, many random restarts) the base is short on 56 and the new source on 5, by 0.5492, 0.3815, 0.2040, 0.1926 and 0.1325; all five have a `Σ_phy` with negative entries. gllvmTMB itself is below that best value on 95. The new source is above gllvmTMB on 95 (base 73). The 184 fits without a search restart have the same log-likelihood to 10 decimals; their total time ratio is 0.997. The 56 restarted fits took 1.198 times as long.
- The 80 "tree" matrices of that set are not ordinary trees: with rows compared to 10 decimals none has all tips distinct (1 to 9 distinct tips among 10 to 20 traits, a single distinct tip in 32 of them), and a Cholesky factorisation fails for 79 of the 80. The fresh sets use coalescent trees with distinct tips.
- Fresh, 1500 in all. Gains up to 14.678, median 1.094. The new source is never below gllvmTMB and above it on 380 (base 309). 1230 fits without a search restart are identical, time ratio 1.000; 270 restarted, 1.089. By kind of `Σ_phy`, fits below gllvmTMB before and after, 10 to 20 traits: tree 28 to 0, tree with unequal tips 14 to 0, tree with a root edge 23 to 0, two independent trees 5 to 0, compound symmetry 4 to 0, random correlation matrix with negative entries 69 to 0, tree with turned signs 19 to 0.
- Sweep. No fit below the base, most negative difference 0. Gains 0.0001 to 8.6879. Iterations ratio 1.080. Without `has_diag` (2075 fits) the time ratio is 1.025; with it (328 fits) 1.291.
- Small. Gains 0.0006 to 7.3008, median 0.4702. No gllvmTMB reference.
- Other shapes, 30 fits each: `K_phy = 1`, `K_W = 1`, `has_diag`, `K_phy = 1` with `has_diag`, an intercept with two covariates of which one varies by trait and site, two identical tips, a trait with no phylogenetic variance. No error. Higher in 1, 8, 9, 4, 11, 3 and 2 of 30.
- 30 traits. Three fits with negative entries in `Σ_phy` ended 1.459, 6.321 and 7.206 higher.

Healthy fits. Every restart of a fit that the base reports as converged ended higher; the smallest gain is 0.0019 (the 240), 0.0106 (fresh), 0.0116 (sweep) and 0.0006 (small). Such fits changed in 52 of 236, 243 of 1448, 83 of 2265 and 666 of 5998.

Fits that had not converged. The search restarts those too, because it improves any point that is not yet an optimum. In the sweep 138 fits were not converged on the base, 109 were restarted, 76 of those gained less than `1e-3`, and 100 of the 138 then reported convergence. The restarted ones took 1.456 times as long; seven `has_diag` fits had three to five search restarts and took 2.4 to 6.1 times as long. One `has_diag` fit went from converged to not converged: it ended 0.978 higher and the restart stopped at the 500-iteration cap. Converged fits, base to new: the 240, 236 to 239; fresh, 1448 to 1475; sweep, 2265 to 2364.

Cost on 60 ordinary fits (the follow-up's benchmark, fastest of four runs, two for 20 traits, four Julia threads):

| p | n | base, seconds per fit | new | time ratio | restarts in 10 fits |
|---|---|---|---|---|---|
| 4 | 50 | 0.0034 | 0.0038 | 1.120 | 0 |
| 4 | 200 | 0.0159 | 0.0164 | 1.029 | 0 |
| 10 | 50 | 0.2021 | 0.2191 | 1.084 | 0 |
| 10 | 200 | 2.4329 | 2.4976 | 1.027 | 0 |
| 20 | 50 | 4.5889 | 4.6512 | 1.014 | 1 |
| 20 | 200 | 36.727 | 37.716 | 1.027 | 0 |

All 60: time 1.026, iterations 1.001. The 59 fits without a restart have the same log-likelihood and the same iteration counts. One fit ended 0.918 higher.

The search alone, timed at a point that is not a fit, against one gradient of the likelihood: with 10, 20, 30, 50 and 80 traits one search costs 0.05 to 45 gradients. The largest case, 80 traits with negative entries in `Σ_phy` and an intercept, has 654 starts and takes 12.5 s (one gradient 0.31 s). A fit that is not moved pays two searches.

Which part matters. Each part was taken out in turn and the changed fits were refitted:

| part taken out | fits that end lower, of the 56 changed fits of the 240 | of the changed fresh fits |
|---|---|---|
| shifts along fixed effects | 7 (by 0.156 to 2.210) | not run |
| shifts along site factors | 1 (0.283) | 0 of 99 |
| sizes along the ray | 1 (0.284) | 0 of 270 |
| turns at the best point | 3 (0.107 to 0.369) | 3 of 270 (0.491 to 0.630) |
| extra sign patterns of `Σ_phy` | 25 (0.005 to 3.831) | 16 of 91 (up to 5.556) |
| second site covariance | 0 | 2 of 270 (0.150 and 0.882) |

The fresh column was cut short for two parts (the first 91 and the first 99 of the 270 changed fits, by number) and not run for one, to make room for the test suite. On 14 small data sets chosen as fixture candidates, the shifts along fixed effects were needed by 8, the extra sign patterns by 1 and the second site covariance by 2.

The one fit that needs the sizes has a `Σ_phy` with two groups of identical tips. The descent from the unscaled start stops there in a narrow valley before it reaches the minimum. With 0.001, 0.01 or 0.05 added to its diagonal the base and the new source end at the same value, which is gllvmTMB's. None of the 667 changed fits among 6000 small ones needs the sizes or the turns.

Tests. `test/auto/test_phy_unique_modes.jl` has 494 assertions: 494 pass without `--check-bounds=yes` and 494 with it. On the base source it gives 101 passed, 14 failed and 18 errors in both modes. `test/auto/test_phy_unique_restart.jl` passes on the new source in both modes, and `test/auto/test_news_fragments.jl` passes 467 of 467 with the new fragment.

Full suite on `4999caeab` in 8 shards (`Pkg.test()` with `GLLVM_TEST_SHARD=k/8`, four Julia threads): 75913 passed, 1 failed and 116 broken markers, plus 14 of 14 in the two README sets. Seven shards exit 0. Passed and broken by shard: 7224 and 4; 9369 and 5, with the one failure; 6345 and 4; 11526 and 5; 5028 and 86; 5236 and 1; 23595 and 5; 7590 and 6. The new test file runs in shard 7 and `test_phy_unique_restart.jl` in shard 8. The failure is `fh.converged` at `test/test_phylo_latent_twin.jl:90`, in a fit by `fit_phylo_latent_gllvm`, a fitter this change does not touch. Shard 2 on the base source `53829b16f`, run the same way, fails at the same line (9368 passed, 1 failed, 5 broken); the per-test counts of the two runs differ in one line, the number of test files (2351 and 2352). The lane's earlier run on main `865411723` has the same failure. The suite ran on the last commit that changes `src/`; the later commits add two fixtures, the news fragment and notes, and the new test file and the news test were run again on that tree.

After an independent review of `425d4c2d6` (22 and 23 December, Totoro):

- The search now runs inside a guard. Without it a covariance that cannot be factorised during the search or its restart ended in a `PosDefException` where the base returns a fit: 26 of 851 fits of data with almost no noise, 35 of 331 noise-free integer tables, and 49 of 200 fits with a `Σ_phy` that is not positive definite. With it none of them does, and the fit in hand is returned.
- 1385 data sets of other designs (4 to 14 traits, 6 to 100 sites; pedigrees, distance kernels, scaled and shrunken trees, independent tips, and five kinds with negative entries; up to three fixed effects). 470 fits ended higher than the base, by up to 158.95, and none lower. Fits below the better of two gllvmTMB fits went from 421 to 19, by up to 0.47; all 19 have fixed effects.
- The same 1385 against the best value from three references (gllvmTMB, a search over all sign patterns on the 936 sets with at most 7 traits, and an optimiser run from the simulated parameters): the base is short on 458 and this source on 21, by up to 0.48, all with fixed effects.
- Nested models, a check that needs no reference. 568 of the data sets were fitted without fixed effects, with an intercept, with an intercept and a site covariate, and with an intercept and one more site factor. The larger model ended below the smaller one in 62 of 1704 pairs on the base, by up to 5.13, and in 2 on this source, by 0.80 and 0.16.
- A higher likelihood did not bring the estimates nearer to the simulated ones. Of the 470 raised fits the covariance block `(σ_phy σ_phy') .* Σ_phy` came nearer in 256 and moved away in 214, and the scales came nearer in 210 and moved away in 260.
- `has_diag = true` on 300 of them with 25 or more sites: 128 higher, none lower, 153 fits below gllvmTMB before and 81 after, 14 of them by more than 1 unit. Where random starts reached the better fit it had another site covariance, which the search holds fixed.
- Time ratio with 4 to 15 traits, fastest of 3 or 7 runs: 1.05 for 96 fits with no negative entry in `Σ_phy`; with a random correlation matrix 1.14 without fixed effects (32 fits), 1.34 with an intercept (32) and 1.42 with an intercept and one slope per trait (32), up to 1.78 with 4 traits.
- `test/auto/test_phy_unique_modes.jl` has 520 assertions after the review. The added ones fail on the change that they are for: the guard, the second site covariance with `has_diag`, more than one search restart, the candidates for a `Σ_phy` with negative entries, and the length of the descent.

After the move onto the queue (23 December, new base `1f5d4846b`: main, PR 2095, two cleanup batches, batches J and K; Trillium, Julia 1.13.0 and 1.10.14):

- The conflicts were in `docs/dev-log/check-log.md` (both sides kept) and in the list of includes in `src/GLLVModels.jl` (batch 2 added a line at the same place; both kept). The change of `src/fit.jl` is line for line the reviewed one.
- The property tests now draw from StableRNGs. The numbers they draw are bit for bit the same on Julia 1.10 and 1.13. With the new draws the descent test missed one of the planted faults (an extrapolated point kept without its test), so it now has 40 starts in place of 4. The file has 844 assertions; on a processor without AVX-512 routines it can have 828, because the signs of zero entries of an eigenvector change the number of candidate patterns.
- Both test files pass on the branch on both Julia versions, with and without `--check-bounds=yes`. With `src/` of the new base `test_phy_unique_modes.jl` gives 36 passed, 18 failed and 21 errors, and `test_phy_unique_restart.jl` 20, 13 and 1, the same in all four runs.
- All 21 faults planted by the author are caught, and 11 of the 16 planted by the reviewer, as before. Taking the guard out is caught. Taking out the last check (that an accepted restart has a finite likelihood in ordinary numbers) is not caught by a test.
- 41 seeds of the property tests: no failure on the branch on either version.
- 3185 of the data sets of the author and the reviewer were fitted again: the log-likelihood equals the reviewed one to 10 decimals in all of them. Against the new base, which has neither restart, 1095 fits end higher and none lower.

## 6. Tests of the Tests

On the base source the file fails: 101 passed, 14 failed and 18 errors. The helpers are missing, and each of the seven fits stops at its lower value with no search stage in the record. 21 changes were planted in the source one at a time: 14 faults (a dropped log-determinant, a wrong sign in the cubic, a wrong rank-two update, a skipped update of `inv(C) m`, a wrong sign in the least-squares step, no least-squares step, a shift at the end of an interval, an uncentred PPCA, an extrapolated point kept without its test, raw means as sizes, an uncentred scatter, the pattern ignored in the first start, and the `K_phy` and `has_diag` terms left out) and 7 parts of the search switched off. The first version of the file failed for 19 of them and passed with the sizes or the turns switched off. Two data sets with 10 and 12 traits were added for those (`test/fixtures/phy_unique_modes/`, gllvmTMB references). Now each of the 21 makes the file fail; with the sizes or the turns switched off it gives 492 passed and 2 failed.

The search for small data sets that need the sizes or the turns covered 6000 fits with 5 to 8 traits and found none, so the two fixtures are larger than the others and are read from files.

## 7a. Issue Ledger

Refs #2067, #1649 and #1179. None is closed by this change. Open work on neighbouring problems, not touched: draft PR #1381 (a guard for the stall at `σ_phy = 0`), issue #1163 (the same stall in `fit_phylo_dep_gllvm`), draft PR #2025 (report converged only when the final gradient meets `g_tol`). No open issue or pull request in GLLVModels.jl or gllvmTMB is about sign-pattern modes. The owner decides on a pull request.

## 8. Consistency Audit

The maths note, the comments in `src/phy_unique_modes.jl` and `src/fit.jl`, the news fragment and this receipt describe the same search, the same margin and the same stage label. The `fit_gaussian_gllvm` docstring does not describe restarts and was not edited. The phase snapshot in `AGENTS.md` was not updated.

## 9. What Did Not Go Smoothly

Three earlier versions of the search were built and measured on the 240 data sets before the final one. Two corrections to the maths came from measurements, not from the derivation: a descent that stops early in a narrow valley (first read as two optima of different size within one sign pattern), and modes that differ in the site covariance. The first version of the maths note said the tree inverses of the confirmation set had been checked; those matrices have coinciding tips and 79 of the 80 cannot be inverted, so the claim was replaced by a theorem with its references and by counts.

On the shared machine every new process waits for a free slot when the account is above 200 cores, so the campaign was rebuilt twice to hold four slots for its whole length. Two stages failed at once because the slot guard uses a variable name that the wrapper also used. A stop command matched its own shell once, and two campaigns overlapped for about 20 seconds. For about two minutes 11 jobs ran where 10 are allowed. The fits with 50 and 80 traits were stopped after the 30-trait ones, because one fit took 34 to 184 seconds under load; the cost at those sizes was measured for the search alone.

## 10. Known Residuals

- No proof of a global optimum. Five of the 240 fits stay below the best value known, all with negative entries in `Σ_phy`, where the best sign pattern is a combinatorial property of `Σ_phy` and the candidates are a heuristic.
- A fit that has not converged is restarted up to five times. That turns many of them into converged fits and costs time; the owner may prefer to skip the search for such fits.
- One `has_diag` fit in the sweep changed its flag from converged to not converged while ending 0.978 higher.
- The sizes along the ray changed one fit in all measurements, on a `Σ_phy` with identical tips.
- The search holds the site covariance at one of two values. A better mode that is below the fit at neither is not found.
- Fits with `X_lv` take another path and are not searched. Missing responses, the EM route and the formula front end were not measured beyond the existing tests.
- Fits with 50 and 80 traits were not run. Julia 1.10 and 1.12, the Documenter build and the Rose audit were not run. gllvmTMB was not run on the sweep, the small set, the other shapes or the 30-trait fits.
- On a singular `Σ_phy` gllvmTMB ends about `1.4e-4` below this fitter; the reason was not looked into.

## 11. Team Learning

Count the observations before trusting a likelihood: one shared draw means one observation for `p` scales, whatever the number of sites. Search what is cheap to search: at a fixed site covariance the scales need `p × p` algebra only, so hundreds of starts cost less than a few gradients. A restart rule needs a test that costs one evaluation and an acceptance rule that cannot lower a fit; then it can be measured on thousands of data sets without fear. Take each part of a rule out in turn before keeping it, and plant a change for each part in the test file. Look at the benchmark matrices themselves: a third of the confirmation set has coinciding tips.

Memory receipt: read the follow-up's report and confirmation, the repository's `AGENTS.md`, and the two after-task notes of #2067. Golden Set: outside this slice.

## 12. Cross-Product Coverage

Covered: Gaussian exact fits with `has_phy_unique`; one or two site factors; no fixed effect, an intercept, a site covariate, a covariate that varies by trait; trees, trees with unequal tips, a root edge, two independent trees, compound symmetry, correlation matrices with negative entries, trees with turned signs, identical tips, a zero row; 3 to 30 traits and 8 to 200 sites; `has_diag`, `K_phy = 1` and `K_W = 1` against the base only. The slice does NOT cover missing responses, the EM and SQUAREM routes, the formula front end, `X_lv`, non-Gaussian families, or interval methods on restarted fits, beyond the existing test files.
