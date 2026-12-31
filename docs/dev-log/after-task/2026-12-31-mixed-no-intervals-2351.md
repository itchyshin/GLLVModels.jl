# Mixed-family fits: interval calls refuse with an ArgumentError (refs #2351)

## Scope

`MixedFamilyFit` had no `confint`, `vcov`, `stderror` or `coeftable` method, so each
raised a bare `MethodError`, with or without `Y`.

## Outcome

Eight methods in `src/families/mixed.jl`, each with and without `Y`, raise an
`ArgumentError` saying that intervals are not available for mixed-family fits.
`coef_table(fit, Y)` calls `confint`, so it now raises the same error. All these calls
raised `MethodError` before. `coef_table(fit)` without `Y` is unchanged: it has no
method for any fit type. No interval method was added. One paragraph in
`docs/src/response-families.md` and a news fragment were updated.

## Checks

Linux, Julia 1.11, one thread.

- `test/auto/test_mixed_no_intervals_2351.jl`: 34 of 34. With the old `mixed.jl`,
  1 passes and 17 fail.
- 14 further mixed, confint and vcov test files pass. No method ambiguity.
- `test/auto/test_news_fragments.jl`: 1 failure, in
  `news/aireml-contrast-closed-form-2172.md`, not touched here.

## Follow-up and Rose verdict

Not run: the full suite (`Pkg.test()`) and the Documenter build, so the Definition of
Done is not fully met until CI has run. No Rose audit was run.
