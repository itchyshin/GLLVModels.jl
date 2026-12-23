# After task: derived profile intervals, three faults in the constrained refit

Date: 2026-12-22. Refs #1649.

## What changed

`src/confint_derived.jl` only. The main fit and the likelihood function are not edited.

- The refit's likelihood (`_derived_safe_nll`) is evaluated from a Cholesky factor of the trait covariance when a loading variance is more than `1e6` times its unique variance and the model has no phylogenetic block. Below that ratio the old path runs unchanged. Cause: the first trial point of a penalty stage is a full steepest-descent step, which put a unique variance near `exp(-64)` beside a loading near `-120`. The Woodbury form returned a negative log-likelihood of `-1.75e13` there and the line search accepted it.
- `_derived_bisect_side` returns `NaN` when the outer end of its final bracket is a failed refit. Before, the midpoint was returned as the bound, with `method = :profile`.
- After its last stage the refit checks for two or more traits with no unique variance of their own (`σ²_B[t] + σ²_W[t]` at most `1e-3` of `σ²_eps`). Such traits are tied to each other, and the log-scale gradient is zero there whether or not the tie is optimal. The split of the unique variances is moved off that floor, which leaves the covariance unchanged, and the last stage runs again. The result is kept only when the objective is lower.
- The `profile_ci_derived` docstring states when a bound is reported and how accurate it is.

No public name is added.

## Evidence

Linux x86_64, Julia 1.13.0, `OPENBLAS_NUM_THREADS=1`. The exact reference is an independent profile with the constraint built into the parameters, a dense Cholesky factor and Newton steps, with no penalty. It matches an R implementation by the scorecard reviewer to 1e-9 on the four bounds he reported.

- The four reported lower bounds were 1.8% to 10% above the exact bound. All sixteen bounds of those two data sets are now within 4.8e-5 relative, `method = :profile`.
- The search fix alone leaves one of the four wrong (a refit that went through the bad likelihood value came back as a success with a deviance of 178 where the exact one is 1.04), so both of the first two changes are needed.
- 1,890 simulated total-variance bounds from 162 fits (`K` 1 and 2, 3 to 8 traits, 50 to 1000 units, unique variances down to 0.002). Before: 45 `NaN`, 109 more than 0.2% from the exact bound, largest 22.8%, every wrong finite bound in an interval that said `:profile`. After, on the 153 fits at the likelihood maximum (1,780 bounds): none `NaN`, median 3.2e-5, 99% within 7.8e-4, largest 2.3e-3.
- Bounds that were within 1e-4 of the exact bound before (1,593): 1,559 identical after. Ten moved in fits at the maximum, by at most 1.63e-4. Twenty-four moved in four fits that are not at the maximum (see Limits).
- Communality and correlation intervals on six data sets, 141 bounds with an exact value: 22 more than 0.001 from it before, 1 after (a correlation, 0.0042 short, unchanged).
- `test/auto/test_total_variance_profile_bounds.jl`: 107 passed, with and without `--check-bounds=yes`. On the code before the change: 51 passed, 14 failed and 4 errored of 69 reached, in both modes.
- Twelve neighbouring test files, 0 failed: `test_parity_omega_phylo_signal` 154, `test_aghq_public_gaussian` 69, `test_confint_derived` 45, `test_confint_method_routes` 199, `test_derived_ci_surfaces` 92, `test_derived_ci_sweep` 10, `test_derived_decisions` 67, `test_profile_better_optimum` 4, `test_profile_ci_derived_search_args_f803` 13, `test_profile_derived_fix` 20, `test_test_file_assignment` 2476, `test_news_fragments` 812.
- Full suite: on `b38df194b` (Trillium, Julia 1.13.0), 28 of 32 shards exit 0 and 79,179 checks pass. The four other shards hold the five failures that `main` has too and nothing else: `test_package_rename_alias.jl:18` and `:20`, `test_phylo_latent_twin.jl:90`, `test_destination_b_a4_s4_tree_julia_own_optimum.jl:281`, `test_confint_offset.jl:621`.

## Limits

- Nine of the 162 simulated fits were 0.011 to 1.23 log-likelihood units below the exact maximum, and two of the nine were flagged `converged = true`. For those two the refits now reach a higher likelihood than the fit, the bounds lie 5% to 9% outside the exact ones, and the call warns that the interval is unreliable (the existing rule for a negative profile deviance). Before the change the same two fits gave bounds within 0.5% of the exact ones and no warning. The likely reason is that fit and refits were stuck in the same tied state; the fit itself was not traced. The fit itself is not repaired here.
- The largest error left on a good fit, 2.3e-3, is the penalty method's own: a refit meets its target only to `|dNLL/dc| / penalty_weight`, about 3e-4 for a variance near 0.15 with 1000 units. Not changed.
- One correlation bound is 0.0042 short before and after. The refit stops early there with two traits near the floor but above the `1e-3` ratio.
- `profile_ci_phylo_signal` is not changed and has a different fault: 5 of 42 checked bounds were 0.007 to 0.045 from the exact bound. The bracket search steps outside `[0, 1]`, the refit there ends at the edge and passes the constraint gate of 0.05, and later refits start from that point.
- Not run: Julia 1.10, the Documenter build, the reader-surface check, R.
- Draft PR 1794 edits the same refit and will conflict with this change in text.
