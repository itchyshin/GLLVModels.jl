# After Task: Documenter missing docs for miss_meta_V

## Goal

Make the PR #1665 documentation build pass Documenter's strict missing-docs
check and the reader-surface checks, without turning `warnonly` on.

## Implemented

Documenter stopped the build because four unexported docstrings were absent
from every canonical `@docs` block: `_fit_gaussian_known_v`,
`_fit_poisson_known_v`, `_exact_pair_marginal_nll`, and
`_fit_gaussian_exact_pair`. Those names are now listed in the known-sampling
covariance block of `docs/src/api.md`, next to `block_V`, `meta_V`,
`meta_known_V`, and `MetaVTerm`. The likelihoods and the docstrings themselves
are unchanged. `.github/` was not edited.

## Mathematical Contract

No likelihood change. The manual now includes the existing statements:
Gaussian known-V marginal `σ² I + V + 1e-8 I`; Poisson log-link Laplace with
the same ridge on `V`; and the `known_sigma_eps = 0` paired-kernel Gaussian
marginal (unridged `V` when supplied).

## Files Changed

- `docs/src/api.md` — four internal names added to the existing `@docs` block.
- `docs/dev-log/check-log.md` — this run's commands and results.
- `AGENTS.md` — phase-snapshot line only.

## Tests Added

None. The failure was a documentation-inclusion check, confirmed by a clean
`makedocs` (`warnonly = false`) rather than by a new `Test.jl` file.

## Benchmark Numbers

Benchmarks: N/A — no hot-path change. The edit is a documentation listing.

## R-Parity Verdict

Parity: N/A — change does not touch the parity surface.

## JET / Allocs / Aqua Verdicts

- JET: not run — no `src/` change.
- Allocs: not run — no hot path.
- Aqua: not run — no exports, dependencies, or `Project.toml` change.
- Package tests: not run. The previous miss_meta_V suite on this branch is unchanged.

## Docs / Examples

`docs/src/api.md` is the user-facing page that already described these fits as
unexported. Local Documenter build: exit 0. Reader surface:
`LANDING_CONTRACT_PASS`, `READER_SURFACE_PASS source_files=23`,
`READER_SURFACE_PASS rendered_pages=37` on `docs/build/1`.

Stale-wording scan on the touched page and the four docstrings: no
`issue #`, `dev-log`, `lane`, `parity fixture`, or `capability ledger` hits.
The rendered API page contains the four docstrings.

## Remaining Risks

CI must still rerun Documenter on the pushed commit. This local build used
Julia 1.13.4, matching the failing workflow's `version: '1'` resolution
(`1.13.4` on 2026-12-08). Full `Pkg.test` was not repeated.

## Rose Audit Verdict

Rose verdict: PASS WITH NOTES — documentation inclusion only; package tests, JET, and Aqua were not re-run because `src/` did not change.
