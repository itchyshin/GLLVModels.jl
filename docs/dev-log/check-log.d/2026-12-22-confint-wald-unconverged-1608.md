# Wald refusal on non-converged fits: bridge profile route repaired

refs #1608, refs #780. PR 1608 merged with main `2567fb2e5`.

The Gaussian bridge profile route (`_bridge_compute_ci_gaussian`) called the Wald
`confint` for its names and estimates, so it raised the new Wald refusal on a fit that
did not converge. It now reads both from the packed layout.

Totoro, Julia 1.13.1, 4 threads, 1 BLAS thread:

- `test/auto/test_bridge_profile_unconverged_1608.jl`: 18 passed. On the merge without
  the repair: 4 passed, 1 error. On main: 16 passed, 2 failed (main has no refusal).
- Bridge profile payloads compared with main by a hash of names, estimates, bounds and
  note: equal for 8 converged fits and for 5 fits that did not converge, one of them a
  complete `bridge_fit` call.
- `test/auto/test_news_fragments.jl`: 159 passed.
- Full suite in 8 shards at `e81f1a2c3`: 69353 passed, 1 failed. The failure is
  `test_phylo_latent_twin.jl:90` (`fh.converged`). The same file gives the same result,
  91 passed and 1 failed, on main `2567fb2e5`.
- Julia 1.10.12, eight interval and bridge test files, the new one included: 937 passed.

After the independent review (help text, error message, tests, `tidy` and `summary`), on
`5f6071458`:

- `test_confint_unconverged_fit_780.jl`: 40 passed. `test_bridge_profile_unconverged_1608.jl`:
  18 passed. Both also with `--check-bounds=yes`.
- Four planted faults, one per Gaussian refusal: all caught.
- `tidy` on 54 Gaussian fits compared with main: terms and estimates identical on all, standard
  errors and bounds identical on the 18 converged fits.
- 91 test files for the changed source files (intervals, bridge, post-fit, `tidy`,
  diagnostics): 7249 passed, none failed, with and without `--check-bounds=yes`.
- Merged with main `b2f7d8133` and the open batch #2102 (`defd52c51`, holds #2101): the text
  merge is clean, but three test files on that batch then fail with the refusal:
  `test_confint_missing_as_mask_1215.jl` (beta-binomial fits to binomial counts) and the two
  Student-t files `test_studentt_est_df_wald_se.jl` and `test_studentt_default_start_1153.jl`.
- The full suite was not repeated.
