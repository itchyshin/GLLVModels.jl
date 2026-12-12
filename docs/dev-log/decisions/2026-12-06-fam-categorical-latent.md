# Recommendation: fam_categorical_latent (categorical response, d = 1)

**Date:** 2026-12-06
**Status:** RECOMMENDATION (not ACCEPTED). Shinichi decides.
**Row id:** `fam_categorical_latent` — a proposed new scorecard row. It is not
`miss_categorical` (categorical predictor with missing values; draft #1681,
`fit_mi_discrete_gllvm`).

## Naming

R has no separate function for this model. The twin call is

```r
gllvmTMB(guild ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE),
         data = dat, trait = "trait", unit = "site",
         family = multinomial(), silent = TRUE)
```

Julia already has the fixed-effect twin, `fit_multinomial_gllvm` /
`fit_gllvm(...; family = Multinomial())`. Those entry points throw
`ArgumentError` on `K` / `num_lv`, and `test/test_multinomial.jl` plus
`test/test_k_argument_check.jl` lock the message substring
`fixed-effects softmax only`. This slice therefore adds a new export,
`fit_multinomial_gllvm_latent`, instead of changing that refusal.

There is no `API_STABLE` / `API_EXPERIMENTAL` list in the repo. The new
exports (`fit_multinomial_gllvm_latent`, `multinomial_latent_marginal_loglik`,
`MultinomialLatentFit`) are documented EXPERIMENTAL.

## Model

Identity stays `docs/dev-log/decisions/2026-08-18-multinomial-identity.md`:
`η₁ ≡ 0`, and a later latent slice uses `K−1` contrast loadings, not one
loading per trait. This slice is that loading: `η_k = β_k + λ_k u` for
`k = 2…K`, `u ~ N(0, 1)` shared by observations with the same site id,
Laplace marginal, no residual contrast variance (`unique = FALSE`). The
`(2π)` factors cancel, matching `laplace_loglik_site` and TMB. A global sign
flip of `λ` leaves the likelihood unchanged; the fitter orients the first
nonzero loading to be ≥ 0.

One observation per site is a valid likelihood and is not separately
identified (two intercepts and two loadings, two free category probabilities).
The parity cell uses replicates that share the site factor.

## Not in this recommendation

Do not route `fit_gllvm(...; family = Multinomial(), K = 1)` to the new
fitter until the locked tests are revised on purpose. Do not alias
`categorical()` or reuse `fit_mi_discrete_gllvm`. Do not promote the
capability ledger from this cell.
