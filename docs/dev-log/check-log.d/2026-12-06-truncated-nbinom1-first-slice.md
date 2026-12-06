# Zero-truncated NB1 first slice (scorecard row fam_truncated_nbinom1)

New `TruncatedNegBin1` marker, `truncated_nbinom1_marginal_loglik_laplace`, `fit_truncated_nbinom1_gllvm` and the `fit_gllvm(Y; family = TruncatedNegBin1())` route, in `src/families/truncated_nbinom1.jl`. gllvmTMB's `truncated_nbinom1()` is exported but rejected by its fitter, and `src/gllvmTMB.cpp` has no family id for it, so the R reference is base-R `dnbinom` written the way gllvmTMB writes its pieces. Fixture generator and outputs: `test/fixtures/truncated_nbinom1/`.

New test file `test/auto/test_truncated_nbinom1_parity.jl`: 80 assertions pass under `julia --project=. test/auto/test_truncated_nbinom1_parity.jl` (Julia 1.10.10, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`). Comparator `|a-b| <= 1e-6 + 1e-4 max(|a|,|b|)`; the largest relative difference is 8.4e-7 (fitted coefficients). The full `Pkg.test()` suite has not been run for this change.
