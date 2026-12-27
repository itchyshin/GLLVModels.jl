# After Task: binomial AGHQ simulate with trials missing at unobserved cells

## Goal

Let `simulate` and the bootstrap interval run on a binomial AGHQ fit whose `N` held no usable count at unobserved cells.

## Implemented

In `src/families/aghq_binomial_fit.jl`, `_binomial_aghq_simulate` reads stored non-finite trials as zero trials when it uses the fit's own trials at the training site count. The validation of an explicit `N` is untouched.

## Mathematical Contract

None changed. A cell with zero trials draws the count 0; such a cell is unobserved, so it is masked in every bootstrap refit and enters no likelihood.

## Files Changed

- `src/families/aghq_binomial_fit.jl`
- `test/auto/test_aghq_binomial_simulate_masked_trials_f808.jl`
- `news/aghq-binomial-simulate-masked-trials-f808.md`

## Tests Added

`test/auto/test_aghq_binomial_simulate_masked_trials_f808.jl`, one testset on fixed data (4 traits, 40 sites, one site and one further cell unobserved, `N` and `Y` both `missing` there). On main `simulate(fit, n)` throws an `ArgumentError` (2 pass, 1 error, testset aborted); in the audit run the bootstrap interval on such a fit returned 0 converged replicates. On the branch: 11 of 11 pass, with at least 6 of 12 bootstrap replicates converged.

## Benchmark Numbers

None. No fit path gained work that scales with the data.

## R-Parity Verdict

gllvmTMB simulates from the fitted object with the stored trial counts and skips missing rows. No R run was made.

## JET / Allocs / Aqua Verdicts

Aqua runs inside the full `Pkg.test` (counts in the pull request body). JET and allocation checks were not run separately.

## Checks Run

Totoro, Julia 1.13.4, `--check-bounds=yes`, private depot. The new test file was run against `origin/main` a88b78d8f (fails) and against this branch (passes); numbers are in "Tests Added". Full `Pkg.test` on Julia 1.12.6 and 1.13.4 is reported in the pull request body.

## Consistency Audit

Found in a read of all `src/families/aghq_*.jl` (lane f8-08-1214, 14 Dec 2026). `_binomial_aghq_refit_kwargs` already maps non-finite stored trials to 0 for the refit; the simulator was the only reader that refused them. The Poisson AGHQ simulator stores a finite offset everywhere and has no such state. Open pull request #1372 edits the validation lines of the same function (wrong-sized `N`); this change leaves those lines alone. `docs/dev-log/check-log.md` is not edited: sibling branches would each append to the same lines.

## GitHub Issue Maintenance

No issue opened or closed.

## What Did Not Go Smoothly

The first version of the test compared two simulated draws from fits with different stored trials; the random stream differs, so that check was replaced by a log-likelihood comparison.

## Team Learning

A stored record that may hold a placeholder needs every reader to agree on what the placeholder means; here the refit helper and the simulator disagreed.

## Remaining Risks

A caller that relied on the error to detect unknown trials at unobserved cells no longer gets it at the training site count. At a new site count the error stays.

## Known Limitations

The fit still stores `NaN` for those trials; `predict` with a different explicit mask that marks such a cell observed is refused as before.

## Next Command

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Rose Verdict

Not reviewed by Rose. Draft pull request.
