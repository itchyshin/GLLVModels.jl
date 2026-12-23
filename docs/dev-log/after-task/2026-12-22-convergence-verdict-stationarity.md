# After task: one shared rule for `converged` after a stop on "no change"

Date: 2026-12-22. Refs #505.

## What changed

- `src/fit_verdict.jl` has two new functions. `_fit_stationarity(objective, x)` tests from
  objective values alone whether `x` is a minimum. `_fit_verdict(res, objective)` is the
  one-argument verdict plus that test for a search that stopped because `x` or the objective
  no longer changed. A search that met its gradient test is not examined.
- The test compares the largest decrease found near the stopping point with
  `max(1e-3, 100 * rounding error of the objective)`. The quantity is the attainable decrease
  `g' H^-1 g / 2`, which does not depend on the units of the data or of the parameters. A flag
  is taken away only with a better point in hand.
- Eight fitters pass their objective: `fit_studentt_gllvm`, `fit_quadratic_gllvm`,
  `fit_nb_gllvm`, `fit_fourthcorner_gllvm`, `fit_gamma_gllvm_grouped`,
  `fit_gamma_gllvm_grouped_cov`, `fit_zip_gllvm_cov` and `fit_rrr_gllvm`. Every other fitter
  is unchanged.
- The rule changes the flag only. One fitter reads its own flag: `fit_studentt_gllvm` sends a
  fit that is not converged to its rescaled retry, so a stalled Student-t fit can now come
  back with the retry's estimates.
- Maths: `docs/dev-log/decisions/convergence-verdict-stationarity.md`. News:
  `news/convergence-verdict-stationarity-505.md`.

## Evidence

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

## Limits

- A fit that met its gradient test is not examined. Ten simulated Gaussian `has_diag` fits
  in units of 1e-4 met it 11 to 52 below the reference optimum.
- The check is a lower bound. It missed 5 of 76 stalled fits: 2 at a jump in the objective
  and 3 that need a long curved path.
- The reference searches can stall as the fitters do. For 7 improved Student-t fits the
  retry ended 0.82 to 1220 above the best value a reference search had reached.
- The main Gaussian route and the phylogenetic xlv fitters do not use the rule. Existing
  tests assert `converged` there for fits that the rule refuses
  (`test/test_phylo_beta_xlv.jl:183`, `test/test_cross_kernel_fit.jl:52`), and open pull
  requests change those lines.
- Open pull requests 1610, 1708 and 1985 rewrite the return line of `fit_quadratic_gllvm`,
  2020 that of `fit_fourthcorner_gllvm`, and 1749, 2015 and 2018 append to
  `src/fit_verdict.jl`. Each conflicts with this change in one place.
- Three simulated Student-t fits come back from the retry at an optimum where the estimated
  degrees of freedom are above 1e6. The fitter's boundary rule reports them as not converged.
- Not run: the suite on Julia 1.10, the docs build, R parity. `fit_nb_gllvm` with
  `n_init > 1` and the parametric bootstrap read the flag; the effect on them was not
  measured.
