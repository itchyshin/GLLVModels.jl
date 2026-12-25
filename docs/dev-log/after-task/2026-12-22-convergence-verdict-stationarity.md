# After task: one shared rule for `converged` after a stop on "no change"

Date: 2026-12-22. Refs #505.

## What changed

- `src/fit_verdict.jl` has two new functions. `_fit_stationarity(objective, x)` tests from
  objective values alone whether `x` is a minimum. `_fit_verdict(res, objective)` is the
  one-argument verdict plus that test for a search that stopped because `x` or the objective
  no longer changed. A search that met its gradient test is not examined.
- The test compares the largest decrease found near the stopping point with
  `max(1e-3, min(100 * rounding error of the objective, 1e-2))`. The decrease that is there,
  `g' H^-1 g / 2`, does not depend on the units of the data or of the parameters; what the
  search finds of it can. A flag is taken away only with a better point in hand.
- Eight fitters pass their objective: `fit_studentt_gllvm`, `fit_quadratic_gllvm`,
  `fit_nb_gllvm`, `fit_fourthcorner_gllvm`, `fit_gamma_gllvm_grouped`,
  `fit_gamma_gllvm_grouped_cov`, `fit_zip_gllvm_cov` and `fit_rrr_gllvm`. Every other fitter
  is unchanged.
- The rule changes the flag only. One fitter reads its own flag: `fit_studentt_gllvm` sends a
  fit that is not converged to its rescaled retry, so a stalled Student-t fit can now come
  back with the retry's estimates. `select_lv`, `sanity_multi`, `fit_nb_gllvm` with
  `n_init > 1`, the parametric bootstrap and the R bridge read the flag of a finished fit.
- Maths: `docs/dev-log/decisions/convergence-verdict-stationarity.md`. News:
  `news/convergence-verdict-stationarity-505.md`.

## Evidence for the first version

Linux x86_64, four threads, `OPENBLAS_NUM_THREADS=1`. Julia 1.13.1 unless a line says
otherwise.

- New tests, `test/auto/test_fit_verdict_stationarity.jl`: 87 pass, with and without
  `--check-bounds=yes`, on Julia 1.13.1 and on 1.10.14. On the base `a16996a22` the same
  file gives 13 passes, 11 failures and 17 errors (15, 9 and 17 on 1.10.14). The errors are
  the unit tests of the new functions. The failures are the fitter relations below.
- Student-t with the response in units of 1e-4, six seeds: on the base three fits report
  converged at 0.24, 1.01 and 1.50 below the log-likelihood of the same model in natural
  units. On the branch all six agree within 5.1e-4.
- Reduced-rank and fourth-corner Poisson fits with the site covariate in units of 1e4, ten
  seeds (the data of the comment of 13 Nov 2026 on issue 505): the base reports 19 of 20 as
  converged at 0.19 to 16.4 below the fit in natural units. The branch reports none of the
  20 as converged, with the same estimates. The fits in natural units keep their flags.
- Full suite, eight shards, `--check-bounds=yes`: 75522 pass, 3 fail, 1 error, 116 broken,
  plus 14 passes in the README examples. The failures and the error are
  `test/test_phylo_latent_twin.jl:90` (`fh.converged`), `test/test_package_rename_alias.jl:18`
  and `:20`, and `test/test_destination_b_a4_s4_tree_julia_own_optimum.jl:281`. Each of the
  three files, run alone on the base in the same setup, fails the same way. The last two
  start a Julia process in the repository's own project, which this setup had not
  instantiated. The suite ran the new test file with 78 assertions; the 9 added afterwards
  ran alone.
- Simulated fits against tight reference searches: 2040 fits of 82 catalogue entries on the
  base, 2016 analysed. At a tolerance of 1e-3, 86 fits report converged without being at an
  optimum and 113 are at an optimum without the flag. With the rule at every fitter: 15 and
  113. With the eight fitters of this change: 54 and 113.
- The same data on the branch build for the eight fitters and three controls, 300 fits: 24
  flags taken, none gained, 287 fits identical. 13 Student-t fits come back with a higher
  log-likelihood, by 0.147 to 1244, and none with a lower one. No fit within 1e-3 of its
  reference optimum lost the flag.
- Cost of the check: a median of 4.9 objective evaluations per parameter, 0.16 percent of
  fitting time over all fits, and at most 111 percent of one fit's own time.

## Correction after review

An independent review found three ways in which the first version missed a stalled fit, and
one page that the docs build needs. What changed:

- The rounding term of the threshold is capped at 1e-2. Before, a jump in the objective next
  to the stop could raise the threshold without limit (2240 and 6.4e7 in two simulated fits).
- Next to a failure region the probe walks away from it. Before, a region 3e-10 or less from
  the stop hid a lower point on the free side.
- Up to six conjugate directions take the place of the second joint step. Before, a covariate
  that was not centred hid the shortfall.
- `GLLVModels._fit_stationarity` is on the low-level reference page. Without it the docs
  build stops, because `docs/make.jl` does not allow a docstring that no page lists.

Evidence for the corrected version, same machine and settings:

- New tests: 205 pass on Julia 1.13.1 and on 1.10.14, with and without `--check-bounds=yes`.
  The same file gives 163 passes, 24 failures and 13 errors with the first version, and 31,
  29 and 35 on the base (33, 27 and 35 on 1.10.14).
- 250 existing test files that use these fitters or their families (119 name one of the
  fitters), without `--check-bounds=yes`: 24371 passed, 1 failed, 25 broken, no errors. The
  failure is `test/test_gamma_beta_upper_boundary.jl:94`, which asserts `converged` for a
  grouped Gamma fit that stops 0.187 below its optimum. The assertion is not changed here.
  The log-likelihoods that its fixture recorded on macOS are 129 and 5.1 below the optimum,
  so on macOS it is expected to fail with the first version too.
- The 218 stops on "no change" of the main run: 75 flags taken (71 before) and 2 stalled fits
  missed (5 before). Cost: a median of 4.9 and at most 16.5 objective evaluations per
  parameter, 2.0 percent of the time of those fits (1.2 before).
- 1280 new fits with the covariate in eight codings, 858 of them converged on the base. More
  than 1e-3 short: 159 on the base, 39 with the first version, 24 with the corrected one. Of
  these 24, 21 met their gradient test. No fit within 1e-3 lost the flag.
- 48 reduced-rank and fourth-corner fits with calendar years as the covariate, all 2.1 to 4166
  short: 25 converged on the base, 10 with the first version, none with the corrected one.
- 320 reduced-rank fits against `glm` and `MASS::glm.nb` in R: 18 converged but short on the
  base, 5 with the first version, none with the corrected one.
- Documenter's document checks (Documenter 1.20.0, draft build): pass. They fail without the
  added page line.

## On the landing queue, 23 December 2026

The change was moved from `a16996a22` to `1f5d4846b` (main, PR 2095, two cleanup batches and
two batches of parity work). What the queue changed:

- `fit_rrr_gllvm` and `fit_fourthcorner_gllvm` centre and scale their covariates (#1882). The
  cases above with units of 1e4 and calendar years no longer stall. They stay as units checks;
  two covariates that are almost the same (`x1` and `x1 + 1e-5 x2`) take their place.
- `QuadraticFit` stores the trial counts. Both changes to its return line are kept.
- `_fit_phylo_ordinal_xlv` has a gradient test of its own (#1290) and does not use this rule.
- `n_init` of `fit_gamma_gllvm_grouped` and the bootstrap of `confint_lv_effects` also read
  the flag. The news and the maths note name them.
- All fitter data in the new tests come from StableRNGs, so they are the same on every Julia
  version. Base Julia's generators gave other data on 1.10 than on 1.13.

Evidence on that base, Linux x86_64 (Trillium), Julia 1.13.0 and 1.10.14:

- New test file, with and without `--check-bounds=yes`: it passes on the branch on both
  versions and fails on the base source (19 failures and 43 errors of 118 reached on 1.10.14).
  With the rule in place but no fitter passing its objective: 34 of 228 fail on 1.10.14, and
  32 or 34 on 1.13.0. Each of ten faults that take the objective away from one call of the
  verdict makes it fail on both versions. A Student-t case (seed 44) was added for the tenth,
  the flag of the rescaled retry.
- Seeds: the stalls of the grouped Gamma, Student-t, reduced-rank, fourth-corner and
  covariate cases were repeated under 40 to 60 changes of the data by a few units of rounding.
  On the branch no such change made a chosen case fail.
- Whole suite in 32 shards on 1.13.0, `--check-bounds=yes`, before that last case was added:
  325174 pass, 3 fail, 2 errors, 101 broken. The five are `test_package_rename_alias.jl:18`
  and `:20`, `test_phylo_latent_twin.jl:90`,
  `test_destination_b_a4_s4_tree_julia_own_optimum.jl:281` and `test_confint_offset.jl:621`.
  Main has the same five.
- 197 existing test files that use these fitters or their families, on 1.10.14: all pass on
  the base and on the branch.
- 300 simulated fits (the eight fitters and three controls, four seeds) on base and branch: 25
  flags taken, none gained, 287 fits identical. 13 Student-t fits come back with a higher
  log-likelihood, none with a lower one. Converged but more than 1e-3 short: 34 on the base, 1
  on the branch, of 297 with a reference. All 236 healthy converged fits keep flag and
  estimates. No reduced-rank or fourth-corner fit loses the flag: #1882 cures them.
- 1200 grouped Gamma fits on each version: 90 flags taken on 1.10.14 and 80 on 1.13.0, none
  within 1e-3 of the best point found. 16 and 18 fits are short and keep the flag. All but one
  stop with a gradient of about 1e-5 or less and at least one shape above 5e7: the gradient
  test is met on the flat side of a large shape. The last one (1.13.0) was examined and is
  0.00105 short, below the threshold that its rounding error gives.
- `n_init = 4`, 400 fits of `fit_nb_gllvm` and `fit_gamma_gllvm_grouped` on small data: the
  start selection dropped every stalled start, and 12 fits on 1.13.0 came back 0.002 to 54
  lower than on the base. The selection now keeps such a start (`converged = false`) unless a
  converged one is within 1e-3; no fit is then more than 1e-6 lower than on the base.
- Documenter build on Julia 1.10: passes, with `_fit_stationarity` on its page.

## Limits

- A fit that met its gradient test is not examined. Ten simulated Gaussian `has_diag` fits
  in units of 1e-4 met it 11 to 52 below the reference optimum.
- The check is a lower bound. The corrected version missed 2 of 76 stalled fits; the first
  missed 5, 2 at a jump in the objective and 3 that need a long curved path.
- The reference searches can stall as the fitters do. For 7 improved Student-t fits the
  retry ended 0.82 to 1220 above the best value a reference search had reached.
- The main Gaussian route and the phylogenetic xlv fitters do not use the rule. Existing
  tests assert `converged` there for fits that the rule refuses
  (`test/test_phylo_beta_xlv.jl:183`, `test/test_cross_kernel_fit.jl:52`), and open pull
  requests change those lines.
- Later note (24 December): the main Gaussian route now has its own, stricter test from
  PR 2125, so the lines above about `fit_gaussian_gllvm` and `test_cross_kernel_fit.jl`
  describe the code before that pull request.
- Open pull requests 1610, 1708 and 1985 rewrite the return line of `fit_quadratic_gllvm`,
  2020 that of `fit_fourthcorner_gllvm`, and 1749, 2015 and 2018 append to
  `src/fit_verdict.jl`. Each conflicts with this change in one place.
- Three simulated Student-t fits come back from the retry at an optimum where the estimated
  degrees of freedom are above 1e6. The fitter's boundary rule reports them as not converged.
- The flag has readers. `fit_nb_gllvm` with `n_init` of 1 and 5 gave the same flags on base
  and branch in 719 fits. In 39 Student-t calls of `select_lv` one ended in an error on the
  branch. Bootstrap intervals of four `fit_zip_gllvm_cov` fits, 40 refits each, used all 160
  refits on the base and 134 on the branch, and interval ends moved by up to 0.13. Four
  `fit_gamma_gllvm_grouped_cov` fits used all 160 on both. These were measured with the
  first version.
- Not run: the whole suite on Julia 1.10, macOS, Windows, R parity outside the reduced-rank
  check.
