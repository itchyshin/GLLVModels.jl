# After Task: zi_binomial trials admission reports a clear error

## Goal

Replace the raw `MethodError` and `InexactError` for a malformed `trials` on the `zi_binomial()` route with an `ArgumentError`.

## Implemented

`_zi_admit` in `src/families/zi_twin.jl` now checks, before any conversion, that `trials` is one integer or a matrix, that a matrix has the size of `Y`, and that every entry is a finite integer-valued real.

## Mathematical Contract

None changed. Every form of `trials` that was accepted before gives the same trials matrix and the same fit.

## Files Changed

- `src/families/zi_twin.jl`
- `test/test_zi_twin.jl`
- `news/zi-binomial-trials-admission-f807.md`

## Tests Added

One testset in `test/test_zi_twin.jl`: seven refused forms (length-p vector, float scalar, string, NaN entry, Inf entry, missing entry, non-integer entry), a wrong-size matrix, and four accepted forms that must give the same log-likelihood. On main six of the seven refused forms raise `MethodError` or `InexactError`. On the branch: 15 of 15 pass.

## Benchmark Numbers

None. No fit path gained work that scales with the data beyond an O(p n) input scan.

## R-Parity Verdict

gllvmTMB validates trials in R before the template is called. The accepted set is unchanged, so parity on valid data is untouched.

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

Convert after validating: `Matrix{Int}(round.(Int, x))` is three places a wrong input can fail with an error that does not name the argument.

## Remaining Risks

None identified.

## Known Limitations

A float scalar such as `4.0` is still refused (now with a clear message). Accepting it would widen the documented input, which is a separate decision.

## Next Command

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Rose Verdict

Not reviewed by Rose. Draft pull request.
