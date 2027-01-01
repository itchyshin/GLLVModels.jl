# After Task: AGHQ Poisson and binomial fits keep the training offset

## Goal

Make an AGHQ `PoissonFit` or `BinomialFit` carry the training offset in `fit.offset`, as the Laplace fit does, so post-fit code without an AGHQ branch does not treat the fit as offset-free.

## Implemented

In `src/families/aghq_poisson_fit.jl` and `src/families/aghq_binomial_fit.jl` the AGHQ return value is built with the `offset` field set to the stored prediction offset when an offset was supplied (`nothing` otherwise). The binomial call also passes `loading_ridge = Inf`, the value the shorter constructor already used.

## Mathematical Contract

None changed. Estimates and `loglik` are untouched. `link_residual` on a Poisson AGHQ offset fit now evaluates `log(1 + 1/mean)` at fitted means that include the offset.

## Files Changed

- `src/families/aghq_poisson_fit.jl`
- `src/families/aghq_binomial_fit.jl`
- `test/auto/test_aghq_fit_keeps_offset_f808.jl`
- `news/aghq-fit-keeps-offset-f808.md`

## Tests Added

`test/auto/test_aghq_fit_keeps_offset_f808.jl`, one testset on fixed data (4 traits, 60 sites, log-exposure offset near log 50). On main `fit.offset` is `nothing` and `link_residual` on the AGHQ fit is 1.71, 2.51, 1.67, 2.28 against 0.094, 0.189, 0.081, 0.161 on the Laplace fit of the same data (9 pass, 4 fail, 2 error). On the branch: 15 of 15 pass.

## Benchmark Numbers

None. No fit path gained work that scales with the data.

## R-Parity Verdict

gllvmTMB computes the link residual from fitted means that include the offset. The Julia Laplace fit already agreed with that; the AGHQ fit now does too. No R run was made.

## JET / Allocs / Aqua Verdicts

Aqua runs inside the full `Pkg.test` (counts in the pull request body). JET and allocation checks were not run separately.

## Checks Run

Totoro, Julia 1.13.4, `--check-bounds=yes`, private depot. The new test file was run against `origin/main` a88b78d8f (fails) and against this branch (passes); numbers are in "Tests Added". Full `Pkg.test` on Julia 1.12.6 and 1.13.4 is reported in the pull request body.

## Consistency Audit

Found in a read of all `src/families/aghq_*.jl` (lane f8-08-1214, 14 Dec 2026). Readers of `fit.offset` were listed: `link_residual` and the `modes = :training` path of `predict`, which refuses AGHQ fits before it reads the field. `predict`, `getLV`, `residuals`, `simulate` and `confint` branch on the AGHQ record first and keep using it. The NB2, Tweedie, ordinal and Delta-Gamma AGHQ result types have no `offset` field and no post-fit methods. Open issues and open pull requests were searched; none covers this. `docs/dev-log/check-log.md` is not edited: sibling branches would each append to the same lines.

## GitHub Issue Maintenance

No issue opened or closed.

## What Did Not Go Smoothly

Nothing.

## Team Learning

When a second fitter returns an existing fit type through a shorter constructor, every defaulted field is a claim about the fit; check each one against what generic post-fit code reads.

## Remaining Risks

Code that tested `fit.offset === nothing` on an AGHQ offset fit will now see a matrix. For logit, probit and cloglog binomial fits the link residual does not depend on the mean, so only the stored field changes there.

## Known Limitations

The stored offset is zero at an unobserved cell whose supplied offset was not finite, as the AGHQ prediction record already was. `link_residual` without a mask therefore averages over those cells too, as it does on a Laplace fit with a finite offset.

## Next Command

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Rose Verdict

Not reviewed by Rose. Draft pull request.
