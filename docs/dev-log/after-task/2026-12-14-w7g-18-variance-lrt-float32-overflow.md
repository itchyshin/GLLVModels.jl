# After Task: variance_lrt widens narrow float log-likelihoods (W7G-18)

## Goal

Stop `variance_lrt` from reporting `LRT = Inf` for finite `Float32` log-likelihoods (Wave 7B audit item W7G-18).

## Implemented

`variance_lrt` converts both log-likelihoods with the new internal `_loglik_float`, which widens to `promote_type(Float64, typeof(float(x)))`, before subtracting and doubling. `Float32` and `Float16` become `Float64`; `BigFloat` stays `BigFloat`.

## Mathematical Contract

`LRT = 2 (l_full - l_reduced)` is unchanged; only the arithmetic width changes. For `Float32` or `Float16` inputs the `LRT` field is now `Float64`.

## Files Changed

- `src/boundary_inference.jl`: `_loglik_float`, one changed line in `variance_lrt`, docstring sentence.
- `test/test_boundary_inference.jl`: new testset.
- `news/variance-lrt-float32-overflow-w7g-18.md`: news fragment.
- `docs/dev-log/check-log.md`: this check.
- `docs/dev-log/after-task/2026-12-14-w7g-18-variance-lrt-float32-overflow.md`: this report.

## Tests Added

One testset, 15 assertions: the audit example, mixed widths, `Float16`, integers, `BigFloat`, NaN refusal. On `main` 11ff898cf with this test file: 63 passed, 6 failed. On this branch: 69 passed.

## Benchmark Numbers

N/A. No hot-path change.

## R-Parity Verdict

gllvmTMB computes `2 * (ll_full - ll_reduced)` in double (`R/chibar.R:164-167`) and gives about 4e38 for the audit example; Julia now gives `4.000000074938373e38`. The p-value is 0 on both sides. The existing R twin test is unchanged and passes.

## JET / Allocs / Aqua Verdicts

- JET and Aqua: run as part of the full `Pkg.test()` below (`test/test_quality.jl`); no failure.
- Allocs: not run. No hot path.

## Checks Run

- `test/test_boundary_inference.jl` on Julia 1.12.6 with `--check-bounds=yes`: 69 passed, 0 failed.
- Full suite, Totoro, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `JULIA_NUM_THREADS=4`, `GLLVM_TEST_SHARD=k/8` for k = 1..8, `julia --project=. -e 'using Pkg; Pkg.test()'` (bounds checks on, Aqua and JET included).
  - Julia 1.12.6: 45340 passed, 0 failed, 0 errored, 115 broken.
  - Julia 1.13.4: 45342 passed, 1 failed, 0 errored, 115 broken. The one failure on 1.13.4 is `test/test_phylo_latent_twin.jl:90` (`fh.converged`), the known baseline failure on that Julia version; this change does not touch that code.
- The full suite ran on the working tree of the code commit (source, test and news fragment). This report and the check-log line were added afterwards and change no code or test.

## Consistency Audit

`rg` over `src/`, `test/` and `docs/` found no caller that depends on the old behaviour. The docstring states the new behaviour.

## GitHub Issue Maintenance

No issue opened or closed. The audit item has no issue number; the draft pull request carries the description.

## What Did Not Go Smoothly

Nothing of note. The worktree needed its own `Manifest.toml` (the file is git-ignored) before the first test run.

## Team Learning

Run the new test file against `main` first to confirm it fails there before trusting a green run on the branch.

## Remaining Risks

Code that relied on a `Float32` `LRT` from `Float32` inputs now receives a `Float64`. No such use exists in `src/` or `test/`.

## Known Limitations

`chibar2_pvalue` and `profile_ci_variance` are unchanged. `chibar2_pvalue(::Float32, q)` already returned a `Float64` p-value.

## Next Command

none. The draft pull request waits for review.

## Rose Verdict

Rose verdict: PASS WITH NOTES. Full suite green on Julia 1.12.6; on 1.13.4 the only failure is the known `test_phylo_latent_twin.jl` baseline. The behaviour change is stated in the news fragment.
