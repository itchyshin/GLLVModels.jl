# After Task: MultinomialFit getLV for issue #1552

## Goal

Make the issue #1552 post-fit calls succeed on a converged `fit_multinomial_gllvm(Y)` fit, including `getLV`.

## Implemented

`predict`, `fitted`, `residuals`, and `simulate` for `MultinomialFit` were already on `origin/main` from PR #1559. The remaining `MethodError` was `getLV(fit, Y)`. `getLV(::MultinomialFit, Y)` now returns an `n×0` score matrix, matching v1 FE softmax with no latent variables. `extract_latent_scores` routes `MultinomialFit` through `_PlainGllvmFit`.

## Mathematical Contract

v1 multinomial is baseline-category softmax with `η₁ ≡ 0` and no latent variables, so the site-score matrix has rank 0 (`n×0`). See `docs/dev-log/decisions/2026-08-18-multinomial-identity.md`.

## Files Changed

- `src/postfit.jl` — `getLV(::MultinomialFit, …)`
- `src/extract_latent_scores.jl` — `MultinomialFit` in `_PlainGllvmFit`
- `test/auto/test_multinomial_postfit_1552.jl` — regression for the issue repro
- `test/test_extract_latent_scores.jl` — comment update for the new `getLV` method
- `docs/src/response-families.md` — post-fit note
- `news/multinomial-postfit-1552.md` — changelog fragment
- `docs/dev-log/after-task/2026-12-24-multinomial-postfit-1552.md` — this report

## Tests Added

`test/auto/test_multinomial_postfit_1552.jl` (24 assertions). Clause: the new test failed before the change (`getLV` was a `MethodError`) and checks a malformed-`K` failure path.

## Benchmark Numbers

N/A — no hot-path change.

## R-Parity Verdict

Parity: N/A — change does not touch the parity surface.

## JET / Allocs / Aqua Verdicts

- JET: not run — targeted family/post-fit tests only
- Allocs: not run — no inner-loop change
- Aqua: not run — no export or Project.toml change

## Checks Run

On `origin/main` `205532c08`, the issue repro gave:

```
predict(fit, Y) OK
fitted(fit, Y) OK
residuals(fit, Y) OK
getLV(fit, Y) FAIL  MethodError: no method matching getLV(::MultinomialFit, ::Matrix{Int64})
simulate(fit, 10) OK
```

After this change, `getLV(fit, Y)` returns `Matrix{Float64}` of size `(40, 0)`.

Targeted tests (`OPENBLAS_NUM_THREADS=1`, Julia 1.10.14):

- `test/test_multinomial.jl`: 65 pass, 0 fail
- `test/test_postfit.jl`: 1106 pass, 0 fail (96+9+10+8+163+160+215+215+216+14)
- `test/auto/test_multinomial_postfit_1552.jl`: 24 pass, 0 fail
- `test/auto/test_news_fragments.jl`: 1948 pass, 0 fail
- `test/test_extract_latent_scores.jl`: 89 pass, 0 fail

## Consistency Audit

`rg` was not required for a no-LV score-matrix addition. `docs/src/response-families.md` now names the multinomial post-fit methods.

## GitHub Issue Maintenance

Issue #1552 remains open until this draft PR is reviewed. No issue comment was posted.

## What Did Not Go Smoothly

`graft` is not installed in this environment, and the checkout has no `graft/` index, so context came from source and git history.

## Team Learning

A post-fit gap can be only partly closed: PR #1559 left `getLV` as a `MethodError` because v1 has no LV.

## Remaining Risks

- `ordination(fit, Y)` on a `MultinomialFit` still fails because `_loadings` has no multinomial method. That call is outside issue #1552.
- Returning `n×0` scores is a convention for rank 0; callers that assume `K ≥ 1` will see an empty second dimension.

## Known Limitations

v1 multinomial still has no latent variables, no loadings, and no Wald/R-bridge route beyond what already exists.

## Next Command

`OPENBLAS_NUM_THREADS=1 julia --project=. test/test_multinomial.jl`

## Rose Verdict

Rose verdict: PASS WITH NOTES — `getLV` now succeeds; `ordination` remains unwired because there are no loadings.
