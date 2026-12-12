# gengamma parameterisation and API (recommendation, 2026-12-06)

Status: recommendation for Shinichi. Not a maintainer decision. The draft
PR records the same points under `DECISIONS (rec)`.

## What gllvmTMB actually ships

`gengamma()` in `R/families.R` (gllvmTMB `main` `79f276a`) is an exported
constructor. Its details say the Prentice (1974) parameterisation, with
fitted `gengamma_Q` controlling shape and the lognormal as the limit at
zero. The validation-debt register (FAM-19) says the multivariate fitter
has no runtime id and must fail with an unsupported-family error. There is
no density in that package to call.

The family-registry table lists dpars `mu`, `sigma`, `nu` with links
log, log, log. That table disagrees with the constructor text: Prentice's
`Q` crosses zero, so it is not a log-linked positive parameter. `nu` on a
log link would be a different distribution.

## Recommendation

Use the constructor text, not the registry row.

- Mean `μ = E[y] > 0`, through the link. Default `log`. Also `identity`
  and `inverse`.
- Scale `σ > 0`, estimated on the log scale.
- Shape `Q` on the identity scale (the `gengamma_Q` parameter).
- The mean exists only when `1 + σ Q > 0`. Otherwise the log-density is `NaN`.
- `|Q| < 1e-8` is the lognormal limit: `log y ~ Normal(log μ − σ²/2, σ²)`.
- `Q = σ` is `Gamma(shape = 1/σ², scale = μ σ²)`.

Julia names the constructor `gengamma`, matching the R function. There was
no existing Julia function for this family. `GenGamma` is the marker the
constructor returns. `fit_gengamma_independent` is the K = 0 fit. `fit_gllvm`
does not fit the family in this slice.

gllvmTMB's constructor currently accepts any `stats::make.link` name,
because `.gllvm_link` does not enforce the documented set. This slice
accepts only `log`, `identity`, and `inverse`.

The repo has no `API_STABLE` / `API_EXPERIMENTAL` list. The new exports are
documented as experimental in their docstrings.

## What this does not decide

Latent-variable Laplace, per-trait versus shared `(σ, Q)` once a latent
dimension exists, `delta_gengamma`, and the mixture constructors named on
the same scorecard row.
