## 1. Goal

Fit the checked intercept-only COM-Poisson model through the package using two real named covariance sources and an estimated shared exponent. Verify one trained blocked fold with real group labels and derived missingness.

## 2. Implemented

The internal fitter reuses source validation and grouped projection from the existing structured-rank helpers, observation-mask and count-support checks, and the native normalized COM-Poisson likelihood. An eigenbasis on the measured group–trait support preserves counts with zero latent variance. Optim BFGS fits signed SD coordinates. The inferred face is verified with inward likelihood scores, two free-coordinate stencils and positive observed free information. The internal fit provides the structured-grid fit fields and a private held-score helper.

## 3a. Decisions and Rejected Alternatives

The new source is included locally by the structured-rank source file. The candidate stores natural variances with exact zeros and one log exponent, so no exponentiated log-SD parameter is used to represent a latent boundary. The clade check used the prescribed **unfitted fixture** variances and loadings from the G64 start, with intercepts computed on the training rows only and exponent started at 0.85. It did not use saved fitted coordinates. The internal default starts use variance 0.25 and loading 0.15 without changing the training intercept rule. The G66 gate checks the fixture-start path.

## 4. Files Touched

- `src/structured_compoisson_rank.jl`
- `src/structured_rank_selection.jl`
- `test/auto/test_structured_compoisson_rank.jl`
- `docs/dev-log/check-log.d/2026-12-16-structured-compoisson-rank.md`
- `docs/dev-log/after-task/2026-12-16-structured-compoisson-rank.md`

Ignored commands, input and source checksums, and output logs are under the coevolution project at `.unlazy/rank-selection/compoisson-boundary/julia/package-g66/`.

## 5. Checks Run

The private branch was created from `b076f48d0a104ddc363654c636f55bea4c223cc4`. Julia 1.13.4 used one runtime and one BLAS thread and only the package dependency environment.

```sh
coevolution="$HOME/Dropbox/Github Local/coevolution"
env JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_LOAD_PATH='@:@stdlib' GLLVM_COMPOISSON_CLADE_FIXTURE="$coevolution/scripts/rank-selection/fixture/compoisson-clades" timeout 720 julia --startup-file=no --project=. -e 'using LinearAlgebra; BLAS.set_num_threads(1); @show VERSION Threads.nthreads() BLAS.get_num_threads(); @assert Threads.nthreads() == BLAS.get_num_threads() == 1; include("test/auto/test_structured_compoisson_rank.jl"); @assert !any(id -> id.name in ("NLopt", "NLopt_jll"), keys(Base.loaded_modules))'
```

Nineteen fixed controls and eleven trained checks passed. The trained fold tests took 52.1 seconds. The post-fit readback matched all 13 raw coordinates, exact active face, exponent, observation totals, training/held log scores, and free and active score diagnostics to the frozen G64 output.

## 6. Tests of the Tests

The new test failed on the base commit because the internal likelihood entry was absent, then passed with the change. It checks exact scalar normalization on the all-zero latent face, retention of a zero-latent trait through scalar count perturbation, missingness vs an explicit mask, invalid variance and group splits, and the existing public unsupported-family behavior.

## 7a. Issue Ledger

Six nonfinite native mode trial evaluations arose in backtracking during the successful fit and were retained in the optimizer diagnostics. The raw optimizer reached GradientNorm in 30 iterations with packed max gradient 3.55e-7. Its right-source trait 1 variance of 1.86e-16 was then inferred active, set to exactly zero, and refined in one step.

## 8. Consistency Audit

The fit retained 858 training and 286 held measurements and estimated a shared exponent of 1.3962467731649113. Training log likelihood was -1253.1919441913244 and held log score was -438.11871514543896. The free-score norm was 1.52e-8, the larger of the inward active scores was -2.17584060, and the smallest free-information eigenvalue was 3.88649. Native mode gradient was below 1.1e-14 and the normalization audit disagreed by 1.14e-12 on training.

The live owner PRs #1485, #1722, and #1988 touch the ordinary selector, CV, and native family files respectively. The scoped patch leaves those paths untouched.

## 9. What Did Not Go Smoothly

Backtracking refused six count-likelihood mode trials and then converged. No optimizer retry was needed.

## 10. Known Residuals

The focused checkpoint leaves the paired adopter check and independent review open. The full package suites and Workflow Q are outside this private checkpoint. Default-start behavior needs its own fit evidence.

## 11. Team Learning

Memory receipt: The hub operating contract and the route check guided source and lease verification. The GLLVModels.jl filename had no project manifest, so this slice used its live repository instructions and the frozen G64 receipts.

Golden Set: The focused package tests cover singular and fully zero prior support and the frozen trained clade fold. Broader suites await a wider checkpoint.

## 12. Cross-Product Coverage

This evidence covers the internal package likelihood, exact boundary fit, and measured held scoring for the stated two-source model and one fixture-start fold. It does NOT cover public rank selector admission, a complete family grid, a default-start guarantee, information criteria at an active boundary or uncertainty calibration.
