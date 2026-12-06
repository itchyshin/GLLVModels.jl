# Decision: fixed_effect_priors naming and Gaussian slice

**Date:** 2026-12-06
**Status:** RECOMMENDATION (not accepted; Shinichi decides)
**Lane:** `cursor/parity-1205-miss-fixed-effect-priors-0c64`
**Scorecard:** `miss_fixed_effect_priors` on `claude/parity-scorecard-1202` (PR #1649)

## Recommendation

Export four experimental names that match the R functions:

- `fixed_effect_priors` — constructor, same link-aware SD as R (`scale * sqrt(v + additional_variance)`, `v = π²/3` logit, `v = 1` probit). It does not fit.
- `FixedEffectPriorTable` — the table it returns (`coefficient`, `mean`, `sd`, plus a calibration record).
- `gllvmTMBcontrol` — only `fixed_effect_priors` and `priors`. Any other R control field throws.
- `GllvmTMBControl` — the object that function returns.

There is no `API_STABLE` / `API_EXPERIMENTAL` constant in this repo. Experimental status is the docstring, `docs/src/api.md`, and this note. Do not treat the names as stable.

## Why a wrapper

`fit_gllvm(priors=)` already penalises the intercept-only Gaussian (`family = Normal()`, `K = 0`) with the same normal and Student-t densities R attaches (`-dnorm`, and `-dt(z, df, log=TRUE) + log(sd)`). This slice converts a finite-SD `fixed_effect_priors` row into that table. R model-matrix names (`traitb`) and the existing Julia names (`traitb::(Intercept)`) both select the same intercept. `Inf` sd drops the row. `logLik` stays the unpenalised Gaussian likelihood at the penalised point, which is what `logLik.gllvmTMB_multi` returns.

`priors=` on the control is forwarded to the existing table. Both arguments cannot be set together, and a keyword `fixed_effect_priors=` cannot be combined with `control` carrying the same field.

## Out of this slice

Binomial logit/probit Laplace fits, latent rank `K > 0`, covariate slopes that are actually fitted, ridge coefficient rows, loading ridge, AGHQ, REML, formula `gllvm()` control wiring, and the rest of `gllvmTMBcontrol`. Standard errors are not compared: R withholds calibrated sampling intervals for these penalised fits.

## Follow-up on the same branch (2026-12-06, still a recommendation)

Binomial `K = 0` logit and probit, and a shared binomial slope through the existing `gllvm(@formula(y ~ 1 + x))` path, are now fitted by translating `fixed_effect_priors` into the prior table that already existed. No new export. `confint` on those fits still throws. The pinned standard errors are the local posterior SDs from the penalised Hessian, the quantity R's `vcov()` returns, not a calibrated interval. Gaussian `K > 0` and species-specific `trait:x` slopes are still not fitted: the prior table rejects Gaussian `K > 0`, and `fit_gllvm` still rejects `X` on a prior-table fit.
