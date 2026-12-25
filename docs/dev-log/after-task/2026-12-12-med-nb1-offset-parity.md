# NB1 offset parity

## 1. Goal

Compare fitted means and randomized quantile residuals between the R and Julia NB1 fitters when exposure varies by observation.

## 2. Implemented

An automatic Julia test reads a 96-row R fixture for a single trait with no latent variables. Both engines fit an intercept and dispersion to the same counts and log exposure. The residual comparison replays the uniforms used by the R diagnostic.

## 3a. Decisions and Rejected Alternatives

The fixture uses one trait to match Julia's scalar dispersion without pooling the R trait dispersions. A frozen R fixture lets the ordinary Julia tests exercise the comparison without building R or TMB.

## 4. Files Touched

Added `test/auto/test_med_nb1_postfit.jl`, the fixture and its generator under `test/fixtures/med_nb1_postfit/`, and this report.

## 5. Checks Run

- `julia +1.12 --project=. --startup-file=no --check-bounds=yes -t 1 -e 'include("test/auto/test_med_nb1_postfit.jl"); include("test/test_nb1.jl")'` on Julia 1.12.6. New test 8 passed, existing NB1 file 34 passed, 0 failed.
- `Rscript --vanilla generate.R` with the private build of gllvmTMB 0.9.2 at `0e60c077003aec9b3b138ace1e6bfd416ac72031`. R's optimizer returned 0 and the fixed Hessian was positive definite.
- Benchmarks, JET, Allocs, and Aqua were outside this test-only change. The full Julia suite was not run locally.

## 6. Tests of the Tests

`julia +1.12 --project=. --startup-file=no --check-bounds=yes -t 1 ../nb1-negative/test_med_nb1_postfit.jl` ran against a private copy of the fixture with one mean and one residual shifted by 0.05. The two corresponding comparisons failed and the six other checks passed.

## 7a. Issue Ledger

CCE-25 fresh parity evidence. No issue updates.

## 8. Consistency Audit

Scope is one untruncated NB1 intercept-only fit with an offset. The absolute tolerance is 1e-6 for the likelihood, dispersion, and per-row comparisons. The GLLVM.jl LOAD-FIRST routing and validation harness guided the source-bound comparison. No Golden Set mistake class was tested.

## 9. What Did Not Go Smoothly

The private R package initially lacked its dependencies on the library path. The retry used the existing dependency library and loaded gllvmTMB from the private library.

## 10. Known Residuals

Coverage is limited to the matched one-trait model. Latent modes and trait-specific dispersion contrasts were outside this check. The Wave 1 PRs modify both shared log files, so this report carries the check-log and snapshot evidence for the item.

## 11. Team Learning

Replaying the same uniform draws tests the public residuals directly and makes the comparison independent of the two random-number generators.

## 12. Cross-Product Coverage

R gllvmTMB `0e60c077003aec9b3b138ace1e6bfd416ac72031` versus Julia main source `78d2a59e3e9f73c98437260a4c5bae9540f07212`. The Julia source passed as written. No parity ledger rows were promoted.

Rose verdict: PASS WITH NOTES. Focused tests and the negative control behaved as expected. Full-suite verification remains outside this receipt.
