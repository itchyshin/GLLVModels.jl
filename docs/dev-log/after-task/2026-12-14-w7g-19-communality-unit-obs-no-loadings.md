# After Task: extract_communality(:unit_obs) without a W loading block (W7G-19)

## Goal

Stop `extract_communality(fit::GllvmFit; level = :unit_obs)` from reporting a communality of 0 for a within-unit tier that has no loading block (Wave 7B audit item W7G-19).

## Implemented

With `level = :unit_obs` and no W-tier loading block (`K_W = 0`), the function returns `NaN` for every trait before any division. Previously a `has_diag = true` fit gave 0 / sigma2_W = 0.

## Mathematical Contract

Tier-scoped communality is shared / total at one tier. Without a reduced-rank term at the tier there is no shared part to report; gllvmTMB returns `NULL`. `NaN` is what a `K_W = 0`, `has_diag = false` fit already returned (0 / 0), so the two `K_W = 0` cases now agree.

## Files Changed

- `src/extractors.jl`: guard in `extract_communality(::GllvmFit)`, docstring paragraph.
- `test/test_extractors.jl`: new testset.
- `news/extract-communality-unit-obs-no-loadings-w7g-19.md`: news fragment.
- `docs/dev-log/check-log.md`: this check.
- `docs/dev-log/after-task/2026-12-14-w7g-19-communality-unit-obs-no-loadings.md`: this report.

## Tests Added

One testset, 12 assertions: `has_diag = true` with `K_W = 0`, the legacy `:W` alias, the no-diagonal fit, unchanged `:unit` and `:total`, and a `K_W = 1` fit that still reports the ratio. On `main` 11ff898cf with this test file: 124 passed, 2 failed. On this branch: 126 passed.

## Benchmark Numbers

N/A. No hot-path change.

## R-Parity Verdict

gllvmTMB `extract_communality()` returns `NULL` when the requested tier has no reduced-rank term (`R/extractors.R:289-298`). Julia now reports no value (`NaN`) there. Returning `nothing` to mirror `NULL` exactly would change the return type and is left as a maintainer question.

## JET / Allocs / Aqua Verdicts

- JET and Aqua: run as part of the full `Pkg.test()` below (`test/test_quality.jl`); no failure.
- Allocs: not run. No hot path.

## Checks Run

- `test/test_extractors.jl` on Julia 1.12.6 with `--check-bounds=yes`: 126 passed, 0 failed.
- Full suite, Totoro, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `JULIA_NUM_THREADS=4`, `GLLVM_TEST_SHARD=k/8` for k = 1..8, `julia --project=. -e 'using Pkg; Pkg.test()'` (bounds checks on, Aqua and JET included).
  - Julia 1.12.6: 45337 passed, 0 failed, 0 errored, 115 broken.
  - Julia 1.13.4: 45339 passed, 1 failed, 0 errored, 115 broken. The one failure on 1.13.4 is `test/test_phylo_latent_twin.jl:90` (`fh.converged`), the known baseline failure on that Julia version; this change does not touch that code.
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

A caller that read the 0 as a real communality now sees `NaN`. `confint(parm = "communality:unit_obs")` already refuses.

## Known Limitations

`extract_ICC_site(::GllvmFit)` on the same kind of fit (audit item W7G-16) is not changed here; it needs a maintainer decision because an existing test pins its current value. `TwoLevelFit` methods are unchanged.

## Next Command

none. The draft pull request waits for review.

## Rose Verdict

Rose verdict: PASS WITH NOTES. Full suite green on Julia 1.12.6; on 1.13.4 the only failure is the known `test_phylo_latent_twin.jl` baseline. The behaviour change is stated in the news fragment.
