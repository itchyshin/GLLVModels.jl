# After Task: Beta-hurdle post-fit methods refuse out-of-support Y

## Goal

Make `getLV`, `predict` and `residuals` for `BetaHurdleFit` refuse the `Y` that `fit_beta_hurdle_gllvm` refuses.

## Implemented

`_beta_hurdle_check_Y` in `src/families/beta_hurdle.jl`, called first in the three methods. It throws `DimensionMismatch` for a wrong row count and reuses the fitter's `_check_twopart_support` with `_tp_unit_ok` for the support (0, or a value in the open interval (0,1)).

## Mathematical Contract

None changed. Results for valid `Y` are identical.

## Files Changed

- `src/families/beta_hurdle.jl`
- `test/test_beta_hurdle.jl`
- `news/beta-hurdle-postfit-support-f807.md`

## Tests Added

One testset in `test/test_beta_hurdle.jl`: four calls (`getLV`, `predict`, `predict(type = :link)`, `residuals`) times five bad values (NaN, -0.4, 1.0, 1.7, Inf), each an `ArgumentError` naming the index, plus wrong row counts. On main the out-of-support cases return finite output (20 checks fail). On the branch: 49 of 49 pass.

## Benchmark Numbers

None. No fit path gained work that scales with the data beyond an O(p n) input scan.

## R-Parity Verdict

gllvmTMB has no Beta-hurdle family. Not applicable.

## JET / Allocs / Aqua Verdicts

Aqua runs inside the full `Pkg.test` (counts in the pull request body). JET and allocation checks were not run separately.

## Checks Run

Totoro, Julia 1.12.6, `--check-bounds=yes`, private depot. The new testset was run against `origin/main` a88b78d8f (fails) and against this branch (passes); numbers are in "Tests Added". Full `Pkg.test` on Julia 1.12.6 and 1.13.4 is reported in the pull request body.

## Consistency Audit

Found in a read of `src/families/twopart.jl`, `zi_twin.jl` and `beta_hurdle.jl` (lane f8-07-1214, 14 Dec 2026). Open issues and open pull requests were searched for the same defect; none covers it. `docs/dev-log/check-log.md` is not edited here: six sibling branches from the same audit would each append to the same lines.

## GitHub Issue Maintenance

No issue opened or closed.

## What Did Not Go Smoothly

Nothing.

## Team Learning

Post-fit methods that re-find the latent mode from `Y` score `Y` again, so they need the fitter's support check. Issue #1548 found this for Delta-lognormal and Hurdle-Poisson; Beta-hurdle lives in its own file and was missed.

## Remaining Risks

A caller that passed a `Y` with an exact 1.0 to `predict` now gets an error, as the fitter already gives.

## Known Limitations

`fitted` and other generics defined outside this file reach the check only if they route through these three methods.

## Next Command

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Rose Verdict

Not reviewed by Rose. Draft pull request.
