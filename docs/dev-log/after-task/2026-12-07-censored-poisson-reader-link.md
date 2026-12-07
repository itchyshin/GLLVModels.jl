# After Task: drop the censored-Poisson issue link

## Goal

Remove the `gllvmTMB` issue URL from the censored-Poisson reader page so the Documenter reader-surface check can pass, without changing the check or the likelihood.

## Implemented

`docs/src/response-families.md` no longer links `censored_poisson()` to `gllvmTMB/issues/1254`. The sentence still says the twin has shipped `censored_poisson()` and Wald SEs via `confint.gllvmTMB_multi`. No source, test, tolerance, or workflow file changed.

## Mathematical Contract

Unchanged. Wald intervals for `CensoredPoissonFit` stay the existing Laplace observed-information path.

## Files Changed

- `docs/src/response-families.md` — issue URL removed.
- `docs/dev-log/check-log.md` — this run.
- `docs/dev-log/after-task/2026-12-07-censored-poisson-reader-link.md` — this report.

## Tests Added

None. The failing check is `tools/check_reader_surface.py`, which already rejects `/issues/<number>` on reader pages. Re-running it is the regression check.

## Benchmark Numbers

N/A — no hot-path change. The edit is one Markdown link.

## R-Parity Verdict

Parity: N/A — change does not touch the parity surface. The existing `fam_censored_poisson` pin was not refit against a new R session; `test/test_censored_poisson.jl` replayed the stored fixture (83 passed).

## JET / Allocs / Aqua Verdicts

- JET: not run — docs-only.
- Allocs: not run — docs-only.
- Aqua: not run — docs-only.

## Checks Run

```
python3 tools/check_reader_surface.py --landing-contract
```

`LANDING_CONTRACT_PASS`. `READER_SURFACE_PASS source_files=23`.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4 \
  julia --project=. --startup-file=no test/test_censored_poisson.jl
```

Julia 1.10.14. 83 passed, 0 failed, 17.2s. `test/test_confint_family.jl` does not mention `CensoredPoisson` and was not run. Full `Pkg.test` was not run.

## Consistency Audit

`rg` for `gllvmTMB/issues/1254` and `/issues/1254` under `docs/src` on this branch: no matches after the edit. README, CLAUDE.md, and `docs/PERF-plus-design.md` were not edited. The sentence that says this package does not yet run paired scorecard receipts was left as written; the stored fixture pin on this branch is a separate test, not an R-bridge route.

## GitHub Issue Maintenance

No issue opened or closed. The note goes on existing PR #1651.

## What Did Not Go Smoothly

The VM had no Julia install. Julia 1.10.14 was installed with juliaup before the test. `Pkg.instantiate` wrote a local `Manifest.toml`, which is gitignored, and did not change the tracked `Project.toml`.

## Team Learning

A reader-page link to an issue number fails `check_reader_surface.py` even when the surrounding claim is about the twin package.

## Remaining Risks

- Full `Pkg.test`, JET, and Aqua were not run.
- The reader sentence still says paired scorecard receipts are not run. That wording was already on the branch; this commit only removes the issue URL.

## Known Limitations

This commit does not change `confint(::CensoredPoissonFit)` or the stored Wald pin.

## Next Command

none — the reader-surface check and `test/test_censored_poisson.jl` are the checks this docs edit needed.

## Rose Verdict

Rose verdict: PASS WITH NOTES — docs-only link removal; full suite, JET, and Aqua were not run, and the pre-existing "no paired receipts" sentence was left in place.
