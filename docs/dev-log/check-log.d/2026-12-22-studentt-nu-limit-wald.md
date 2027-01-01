# Student-t fits at the Gaussian limit keep Wald intervals

refs #1608. `_require_converged_for_wald!` lets a `StudentTFit` with `nu_boundary` through.

- `test_confint_unconverged_fit_780.jl`: 49 passed. Without the change the new test set errors.
  `test_studentt_est_df_wald_se.jl` 51 and `test_studentt_default_start_1153.jl` 6 passed, where
  they had 3 errors and 1 error. Totoro, Julia 1.13.1.
- Full suite, 32 shards on Trillium, Julia 1.13.0, `--check-bounds=yes` (job 3188272): 79223
  passed. The five checks that did not pass are the five that fail on batch K alone.
- The fitter overwrites its own convergence verdict when an estimated `ν` passes 1e6, so the
  exemption cannot see a second reason. A measuring copy of the fitter kept that verdict, on 480
  simulated data sets (job 3188491). With default settings 256 of 360 fits were at the limit, and 4
  of them had also run out of iterations. All 4 had one trait on a scale 100 times larger (26 such
  fits). With the optimiser cut off at 30 or 100 iterations it was 32 of 60.
- Every one of these 316 fits reports `pd_hessian = false` in its interval table.
