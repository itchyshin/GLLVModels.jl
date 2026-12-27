# After Task: finite loading_ridge on masked, offset and AGHQ Gaussian fits

## Goal

Stop `fit_gaussian_gllvm` from silently dropping a finite `loading_ridge` on the routes that maximise an unpenalised objective.

## Implemented

In `src/families/aghq_gaussian_fit.jl`, `fit_gaussian_gllvm` raises an `ArgumentError` when a finite `loading_ridge` is combined with an eligible `aghq` request, an `offset`, or a mask (given or derived from `missing`) that hides at least one cell. One docstring paragraph states the rule.

## Mathematical Contract

None changed. On main the penalty entered only the closed-form warm start on these routes; the masked or offset refit and the AGHQ objective are unpenalised, so the returned estimate was the unpenalised one. The combinations are now refused instead of answered with a different model.

## Files Changed

- `src/families/aghq_gaussian_fit.jl`
- `test/auto/test_gaussian_ridge_refused_f808.jl`
- `news/gaussian-ridge-mask-aghq-refused-f808.md`

## Tests Added

`test/auto/test_gaussian_ridge_refused_f808.jl`, one testset on fixed data (5 traits, 60 sites, rank 1). It checks that the ridge shrinks the loadings on the complete-data route, that the five unsupported combinations raise an `ArgumentError` naming "finite loading_ridge", and that a mask hiding nothing, `aghq = 1`, `loading_ridge = Inf` and plain AGHQ behave as before. On main: 5 pass, 10 fail. On the branch: 15 of 15 pass.

## Benchmark Numbers

None. No fit path gained work that scales with the data.

## R-Parity Verdict

gllvmTMB applies its loading penalty inside the objective it optimises, so it has no route where the penalty is requested and not applied. No R run was made.

## JET / Allocs / Aqua Verdicts

Aqua runs inside the full `Pkg.test` (counts in the pull request body). JET and allocation checks were not run separately.

## Checks Run

Totoro, Julia 1.13.4, `--check-bounds=yes`, private depot. The new test file was run against `origin/main` a88b78d8f (fails) and against this branch (passes); numbers are in "Tests Added". Full `Pkg.test` on Julia 1.12.6 and 1.13.4 is reported in the pull request body.

## Consistency Audit

Found in a read of all `src/families/aghq_*.jl` (lane f8-08-1214, 14 Dec 2026). `fit_binomial_gllvm` already refuses `loading_ridge` with `aghq`; the Poisson, NB2, Tweedie, ordinal and Delta-Gamma AGHQ fitters take no ridge keyword. The message contains "finite loading_ridge", the phrase `ridge_path` uses to rethrow a caller error. Open issues and open pull requests were searched; none covers this. `docs/dev-log/check-log.md` is not edited: sibling branches from the same audit would each append to the same lines.

## GitHub Issue Maintenance

No issue opened or closed.

## What Did Not Go Smoothly

Nothing.

## Team Learning

A keyword that only one of several internal routes honours needs a refusal on the others; a warm start that receives the keyword makes the gap invisible in the output.

## Remaining Risks

Code that passed `loading_ridge` together with a mask, an offset or `aghq` now gets an error where it used to get an unpenalised fit. `ridge_path` with a mask or offset in its fit keywords now rethrows this error; it used to return the same unpenalised fit for every `tau`.

## Known Limitations

The ridge is still not implemented for masked, offset or AGHQ Gaussian fits. Whether it should be is a design question for the maintainer, not decided here.

## Next Command

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Rose Verdict

Not reviewed by Rose. Draft pull request.
