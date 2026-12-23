# After-task: CensoredPoissonFit confint (parity scorecard `fam_censored_poisson`)

## Goal

Restore Wald SEs for right-censored Poisson GLLVM fits so the parity scorecard row no longer reports `SE_FAILED` (`confint(::CensoredPoissonFit, …)` MethodError).

## Root cause

`CensoredPoissonFit` was absent from the `_CIFit` union in `src/confint_family.jl` and had no `_family_ci` adapter. The scorecard calls `confint(f, Y)` with only the response matrix; censor design must travel on the fit.

## Change

- Store Laplace slot encoding `Yc`/`Nc` on `CensoredPoissonFit` at fit time.
- Add `_family_ci(::CensoredPoissonFit, …)` (Wald/profile/bootstrap via shared layer) and list the type in `_FamilyFit` / `_OffsetCIFit`.
- Document interval support in `docs/src/response-families.md`.

## Files

- `src/families/censored_poisson.jl`
- `src/confint_family.jl`
- `test/test_censored_poisson.jl`
- `docs/src/response-families.md`

## Tests (local)

```text
julia --project=. test/test_censored_poisson.jl
Test Summary: censored_poisson family (Julia-forward) | Pass 53 Total 53
```

Env: Julia 1.13.4 (juliaup release), `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`.

## R-parity

Julia-forward family; no gllvmTMB Δ on SEs in this VM (no R bridge). Scorecard row shape validated via in-repo simulation matching scorecard seed/size sketch.

## Risks

- Bootstrap refit keeps the fixed censor design from `Nc`; does not resample which cells are censored (design-fixed, as in the scorecard).

Rose verdict: PASS WITH NOTES — no R SE Δ in this run; Julia contract and targeted tests green.