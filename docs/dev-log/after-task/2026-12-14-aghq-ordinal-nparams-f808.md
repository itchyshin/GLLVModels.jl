# After Task: parameter count of the ordinal AGHQ fit

## Goal

Make `_nparams` of an `OrdinalPerTraitAGHQFit` equal the number of estimated parameters.

## Implemented

One method in `src/families/aghq_ordinal.jl`: `_nparams(fit::OrdinalPerTraitAGHQFit)` returns `p + (pK - K(K-1)/2) + Σ(C_t - 2)`, the formula of `_nparams(::OrdinalPerTraitFit)` in `src/postfit.jl`.

## Mathematical Contract

The model has `p` intercepts, `pK - K(K-1)/2` free loadings and `C_t - 2` free cutpoint increments per trait (the first cutpoint is fixed at 0). That is the length of `theta_packed`. No estimate or likelihood changed.

## Files Changed

- `src/families/aghq_ordinal.jl`
- `test/auto/test_aghq_ordinal_nparams_f808.jl`
- `news/aghq-ordinal-nparams-f808.md`

## Tests Added

`test/auto/test_aghq_ordinal_nparams_f808.jl`: four traits with 4, 4, 4 and 3 categories, `K = 1` and `K = 2`, `aghq = 1` and `aghq = 5`. The count must equal the Laplace fit's count and the length of `theta_packed`. Counts on main and on the branch are in the pull request body.

## Benchmark Numbers

None.

## R-Parity Verdict

Not a parity change. gllvmTMB counts the ordinal log-increments among its fixed parameters.

## JET / Allocs / Aqua Verdicts

Not run separately for this one-method change.

## Checks Run

Totoro, `--check-bounds=yes`, private depot: the new test file on main and on the branch (Julia 1.12.6 and 1.13.4), and the ordinal AGHQ test files on the branch. Counts are in the pull request body. A full `Pkg.test` was not run for this branch; see the pull request body.

## Consistency Audit

Found by calling the same post-fit functions on the four AGHQ-only fit types and on their Laplace twins (lane f8-08-1214, second pass, 14 Dec 2026). `NBGroupedAGHQFit`, `TweedieGroupedAGHQFit` and `DeltaGammaAGHQFit` define `_nparams` and agree with their twins (12, 13 and 16 on the check data). Only the ordinal type was missing it.

## GitHub Issue Maintenance

No issue opened or closed.

## What Did Not Go Smoothly

Nothing.

## Team Learning

A generic fallback that counts "whatever fields exist" hides a missing method: the call succeeds and the number is wrong.

## Remaining Risks

None known. The count is read by `compare_fits_dep_vs_two_psi` and by `select_lv`.

## Known Limitations

`dof`, `loglikelihood`, `aic` and `bic` still have no method for the four AGHQ-only fit types (a raw `MethodError`, also from `select_lv` with `aghq`). Adding them is a public-method question, logged as Q-F8-7.

## Next Command

```sh
julia --project=. --check-bounds=yes -e 'using Test; include("test/auto/test_aghq_ordinal_nparams_f808.jl")'
```

## Rose Verdict

Not reviewed by Rose. Draft pull request.
