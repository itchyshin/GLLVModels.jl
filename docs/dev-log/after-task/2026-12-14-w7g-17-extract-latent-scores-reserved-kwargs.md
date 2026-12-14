# After Task: extract_latent_scores reserves rotate and component (W7G-17)

## Goal

Stop a forwarded `rotate` or `component` keyword from replacing the native innovation score that `extract_latent_scores` documents (Wave 7B audit item W7G-17).

## Implemented

`extract_latent_scores(fit, y; level, kwargs...)` now checks `kwargs` before forwarding. `rotate` other than `false` and `component` other than `:innovation` throw an `ArgumentError` that points to `getLV`. The two matching values are dropped from the forwarded keywords, so they are not passed twice and `component = :innovation` does not reach a `getLV` method that lacks the keyword. The check runs before the `level = :unit_obs` early return.

## Mathematical Contract

No likelihood or estimator change. The returned quantity is unchanged for every call that passes neither keyword: the posterior mean or Laplace mode of the unit-level latent score, unrotated, innovation component.

## Files Changed

- `src/extract_latent_scores.jl`: keyword check, helper `_latent_scores_forwarded_kwargs`, docstring paragraph.
- `test/test_extract_latent_scores.jl`: new testset (Gaussian fit, `X_lv` fit, NB1 fit).
- `news/extract-latent-scores-reserved-kwargs-w7g-17.md`: news fragment.
- `docs/dev-log/check-log.md`: this check.
- `docs/dev-log/after-task/2026-12-14-w7g-17-extract-latent-scores-reserved-kwargs.md`: this report.

## Tests Added

One testset, 20 assertions with K = 2 fixtures. On `main` 11ff898cf with this test file: 86 passed, 8 failed, 1 errored. On this branch: 95 passed.

## Benchmark Numbers

N/A. No hot-path change.

## R-Parity Verdict

gllvmTMB `getLV(rotate = "none")` returns `ord$scores` unrotated (`R/output-methods.R:286-294`). Julia now cannot return anything else from this extractor. No numeric fixture changed.

## JET / Allocs / Aqua Verdicts

- JET and Aqua: run as part of the full `Pkg.test()` below (`test/test_quality.jl`); no failure.
- Allocs: not run. No hot path.

## Checks Run

- `test/test_extract_latent_scores.jl` on Julia 1.12.6 with `--check-bounds=yes`: 95 passed, 0 failed.
- Full suite, Totoro, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `JULIA_NUM_THREADS=4`, `GLLVM_TEST_SHARD=k/8` for k = 1..8, `julia --project=. -e 'using Pkg; Pkg.test()'` (bounds checks on, Aqua and JET included).
  - Julia 1.12.6: 45341 passed, 0 failed, 0 errored, 115 broken.
  - Julia 1.13.4: 45343 passed, 1 failed, 0 errored, 115 broken. The one failure on 1.13.4 is `test/test_phylo_latent_twin.jl:90` (`fh.converged`), the known baseline failure on that Julia version; this change does not touch that code.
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

A caller that passed `rotate = true` or `component = :total` on purpose now gets an error instead of a rotated or mean-shifted matrix. No such call exists in `src/`, `test/` or `docs/`.

## Known Limitations

`getLV` itself is unchanged. Fit types that need an extra positional `getLV` argument still refuse as before.

## Next Command

none. The draft pull request waits for review.

## Rose Verdict

Rose verdict: PASS WITH NOTES. Full suite green on Julia 1.12.6; on 1.13.4 the only failure is the known `test_phylo_latent_twin.jl` baseline. The behaviour change is stated in the news fragment.
