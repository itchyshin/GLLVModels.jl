# After Task: zi_marginal_loglik_laplace input checks

## Goal

Stop `zi_marginal_loglik_laplace` from returning a finite value for out-of-support data, and replace raw kernel errors with an `ArgumentError`.

## Implemented

In `src/families/zi_twin.jl`, `zi_marginal_loglik_laplace` checks after its shape checks that `Y` holds finite non-negative integers, that every `phi` is positive (`zi_nbinom2()`), and that `trials` holds finite non-negative integers (`zi_binomial()`).

## Mathematical Contract

None changed. Valid input gives identical values. `y > trials` is still `-Inf` (zero likelihood), not an error.

## Files Changed

- `src/families/zi_twin.jl`
- `test/test_zi_twin.jl`
- `news/zi-marginal-admission-f807.md`

## Tests Added

One testset in `test/test_zi_twin.jl`: three families times four bad counts (-1, NaN, 0.5, Inf), bad `phi` (negative, zero, NaN), bad `trials` (5.5, NaN), and the forms that must stay admitted. On main a negative or NaN count returns a finite value (for example -22.75 for an all-negative matrix) and the others raise `InexactError` or `DomainError`: 12 of 18 family checks fail. On the branch all pass.

## Benchmark Numbers

None. No fit path gained work that scales with the data beyond an O(p n) input scan.

## R-Parity Verdict

gllvmTMB admits the response in R (`fit-multi.R`) before the template sees it. Parity on valid data is untouched.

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

A public likelihood whose kernel branches on `y > 0` treats every non-positive value as a zero. The fitter's admission does not protect a direct call.

## Remaining Risks

The check costs one pass over `Y` per call, which is small against the per-site mode searches.

## Known Limitations

The other public two-part marginals in `twopart.jl` still score a negative or NaN entry as a zero on a direct call; their fitters check the data, and the #504 bootstrap tests rely on some out-of-support draws failing softly, so that change needs a decision.

## Next Command

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Rose Verdict

Not reviewed by Rose. Draft pull request.
