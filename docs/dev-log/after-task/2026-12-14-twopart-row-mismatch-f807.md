# After Task: two-part marginals refuse a Y whose rows do not match the loadings

## Goal

Stop the two-part Laplace marginals from reading out of bounds when `Y` and the loadings disagree on the number of traits.

## Implemented

`_check_twopart_site_rows` in `src/families/twopart.jl`, called at the top of `_twopart_mode_search` (the one entry every site evaluation and `getLV` goes through), and a matching check at the top of `twopart_marginal_loglik_laplace` so a `Y` with no columns is checked too. Both throw `DimensionMismatch`. A per-species family vector whose length is not p is refused the same way.

## Mathematical Contract

None changed. For matching shapes every value is bit-identical: the check is a length comparison before the first arithmetic operation.

## Files Changed

- `src/families/twopart.jl`
- `test/test_twopart_input_check.jl`
- `news/twopart-row-mismatch-f807.md`

## Tests Added

One testset in `test/test_twopart_input_check.jl`: ten public marginals, each with p rows (finite), p - 1 rows and p + 1 rows (`DimensionMismatch`), plus `twopart_loglik_site`, `_twopart_mode`, a short family vector and an empty `Y`. On main: 20 of the 30 marginal checks fail (with bounds checking off, the short `Y` returns a finite number, for example -139.21 for a 3-row `Y` against 4-row loadings; with `--check-bounds=yes` it is a `BoundsError`). On the branch: 36 of 36 pass.

## Benchmark Numbers

None. No fit path gained work that scales with the data beyond an O(p n) input scan.

## R-Parity Verdict

Not applicable: gllvmTMB builds its data from one long-format table and has no separately supplied loadings matrix.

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

A loop under `@inbounds` whose bound comes from one argument and whose index goes into another needs an explicit shape check; broadcasting catches the vectors but not the indexed response.

## Remaining Risks

A caller that relied on the old behaviour for a mismatched `Y` now gets an error. No such caller exists in `src` or `test`.

## Known Limitations

The AGHQ and variational two-part routes have their own loops and are outside this lane's files; they were not audited here.

## Next Command

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Rose Verdict

Not reviewed by Rose. Draft pull request.
