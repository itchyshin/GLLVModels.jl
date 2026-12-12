# Remaining gengamma delta variants (recommendation, 2026-12-06)

Status: recommendation for Shinichi. Not a maintainer decision. The draft
PR records the same points in a comment under `DECISIONS proposal`. Nothing
here is exported, and no default of an existing function changed.

## What gllvmTMB actually ships

`delta_gengamma(type = "poisson-link")`, `delta_gamma_mix()`,
`delta_lognormal_mix()` (standard and poisson-link),
`delta_truncated_nbinom1()`, and `delta_truncated_nbinom2()` are
constructors in `R/families.R` (gllvmTMB `main`
`79f276a56ed3c2c48fadc38c96e6e0feb514a668`). The validation-debt register
(FAM-19) marks the generalised-gamma and mixture families
constructor-only. `src/gllvmTMB.cpp` has a one-part `truncated_nbinom2`
case (family id 11). It has no case for these delta constructors, so R
does not fit them and there is no gllvmTMB density to call. Pins in this
slice are labelled REFERENCE-FORMULA.

## Recommendation

Keep the checks unexported. `fit_gllvm` still refuses `gengamma()`.

- Poisson-link follows Thorson (2018) with area swept fixed at 1. There
  is no offset argument. `n = exp(η1)` is the expected number of groups,
  `w = exp(η2)` is biomass per group, the encounter probability is
  `1 - exp(-n)`, and the positive-component mean is `n * w / p`. A zero
  contributes `-n`. This is the poisson-link reparameterisation, not an
  exact compound-Poisson sum of group biomasses.
- `delta_gamma_mix` is a standard hurdle only. Its constructor has no
  poisson-link type. `delta_lognormal_mix` has both types. On the
  poisson-link type the mixture mean, not the smaller component, is
  `n * w / p`. There is no `delta_nbinom2_mix` constructor, so that
  combination is not implemented.
- `delta_truncated_nbinom1` and `delta_truncated_nbinom2` are standard
  hurdles. The count parameter is the untruncated mean, which is the
  `mu` inside those constructors' `linkinv`. The positive density is
  `log f_NB(y) - log(1 - P(Y = 0))`. NB2 uses size `φ`. NB1 uses size
  `μ/φ`. On the density grid the NB2 positive part matches the existing
  one-part `_glm_logpdf(TruncatedNegBin2)` with max abs 0. That check
  does not change the one-part family.
