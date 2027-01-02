# Common pitfalls

A short guide to the things that most often trip people up when fitting GLLVMs.

## Latent factors are identified only up to rotation and sign

The loadings `Λ` and the factor scores are not unique: any rotation
`Λ → Λ R` (with `R` orthogonal) gives the same fit. So **do not compare raw
`Λ` across fits or against a known truth** — compare rotation-invariant
quantities instead:

- the model-implied covariance `Σ_y = Λ Λᵀ + Ψ` (`sigma_y_site`),
- per-response communalities (`communality`),
- cross-response correlations (`correlation`).

For a fixed, interpretable orientation, rotate the loadings (e.g. varimax)
*after* fitting.

### R bridge Wald table vs `loadings`

When you call `bridge_fit` with `ci_method = "wald"` (or profile/bootstrap), the
optional `ci_param_names` / `ci_estimate` / `ci_lower` / `ci_upper` rows for
`Lambda[...]` use the **same engine-native packing** as the internal objective.
The flat `loadings` field in the same payload is a **rotated** matrix for
readability. Both give the same `Λ Λᵀ`; individual loadings can differ in sign or
rotation (especially at `d > 1`). Do not expect each Wald `Lambda` row to equal
the corresponding entry in `loadings` — use `ci_estimate` for the interval's
center.

## Choose the number of factors `K` deliberately

Too few factors miss real structure; too many invite over-fitting and weak
identifiability. Compare a few values of `K` by log-likelihood / information
criteria, and prefer the smallest `K` that captures the covariance you care
about.

For the **per-species residual** Gaussian model
(`Σ = Λ Λᵀ + diag(ψ)`, one ψ per response via `fit_gaussian_pervar_gllvm` or
`pervar = true`), both Λ and ψ are identified only when **(p − K)² ≥ p + K**
(Ledermann bound): e.g. `p = 4` allows `K ≤ 1`, `p = 5` allows `K ≤ 2`,
`p = 10` allows `K ≤ 6`. The shared-residual fitter `fit_gaussian_gllvm` (one
`σ_eps` for all traits, the model fitted in the Quick start) uses a different
condition; requiring `K < p` there is a warm-start limit, not this identifiability
bound. `fit_gaussian_pervar_gllvm` rejects inadmissible `K` before fitting.

**`K = p` in the shared-residual model.** `fit_gaussian_gllvm` accepts `K = p`, but
`Λ` and `σ_eps` are then not separately identified. With `p` factors `Λ Λᵀ` can take
up any part of `σ_eps² I`, so every `σ_eps` from 0 up to the square root of the
smallest eigenvalue of the fitted `Σ = Λ Λᵀ + σ_eps² I` gives the same
log-likelihood, and `converged = true` does not say otherwise. Do not interpret
`σ_eps`, the loadings or a split of variance into shared and residual parts from
such a fit. `K = p − 1` already fits any positive-definite `Σ`, with `σ_eps²` equal
to its smallest eigenvalue.

## Check convergence

`fit_gaussian_gllvm` warm-starts from PPCA and usually converges in a step or
two; the non-Gaussian fitters use L-BFGS over a Laplace marginal. Always check
the `converged` flag — if it is `false`, try a different start or more
iterations. `converged = true` alone is not the go-ahead to read the results:
it means the optimizer stopped at a stationary point, not that it found the
global maximum. For non-Gaussian fits with `K ≥ 2`, refit from several starts
(`n_init` is available on the Poisson, NB2, Student-t and grouped Beta, Gamma, NB1 and Tweedie
Laplace routes; check the fitter docstring for other families). On most routes `n_init` keeps the
highest log-likelihood among the converged starts; the NB2, Gamma and Student-t rules differ, so read
the docstring. Do this before reading loadings or comparing AIC. Standardising responses to a common scale helps the Gaussian path.

## One species (`p = 1`) with `K ≥ 1`

With a single response row, the loading of a latent variable is **not identified**
for two cases:

- a `Normal()` response, because the likelihood depends on the loading and the
  residual variance only through `loading² + σ²`;
- a `Binomial()` response with one trial per cell, because the sites are then
  exchangeable Bernoulli draws and the marginal likelihood depends on the
  intercept and the loading only through `P(y = 1)`.

`fit_gllvm(Y; family, K = 1)` still accepts such a matrix, returns finite
estimates with `converged = true`, and prints no message. The loading it reports
is wherever the optimiser stopped, so do not read it. In one Normal example
(40 sites, `Random.seed!(1)`) loadings of 0, 0.18, 0.35, 0.53 and 0.70, each with
the residual variance adjusted to keep `loading² + σ²` fixed, all give the
log-likelihood -47.1072025987138 to 1.5e-14. For one species with a `Binomial()`
response, fit `K = 0`, which gives the same log-likelihood. The Normal fitter
refuses `K = 0` (`K must lie in 1:p`), so for a `Normal()` response use the sample
mean and variance directly: at `p = 1` the `K = 1` log-likelihood equals that of
an ordinary Normal sample. Other families (for example Poisson) have a curved
optimum at `p = 1` and are not covered by this statement. They accept `K = 0`,
but for Poisson, NB2, Gamma and Beta that fits a model without the latent
variable, which is a different model, not the same fit.

The R packages do not give a clean answer either. gllvmTMB 0.7.1 stops at `p = 1`
for the `0 + trait` form with a raw error (`contrasts can be applied only to
factors with 2 or more levels`). CRAN `gllvm` 2.0.15 fits the Normal case with
`num.lv = 1`, gets the same log-likelihood as `num.lv = 0`, and warns that two
parameters have negative variance estimates. Whether Julia should warn or refuse
here is an open design question (#1201).

## Fewer sites than species (`n < p`)

The closed-form Gaussian fitter `fit_gaussian_gllvm` requires `n_sites ≥ p` and
throws an `ArgumentError` below that. Every route built on it inherits the
requirement: `fit_gllvm(Y; family = Normal(), K)` (also through `@formula` and
when `K` is left for `select_lv` to choose), the masked / offset / `aghq` Gaussian
route, `family = Lognormal()` (a Gaussian fit to `log(Y)`), and the R bridge's
`"gaussian"` and `"lognormal"` families. The Laplace-fitted families (Poisson,
binomial, negative binomial and the others) have no such condition and fit with
`n_sites < p`. Treat such fits as weakly identified: check
`converged`, expect binomial fits to reach the Laplace saturation region sooner
(the fit then warns and reports it through `saturation`), and prefer a small `K`.

The Gaussian refusal is an **implementation limit** of the closed-form fitter, not a
finding that the Gaussian model cannot be identified with fewer sites than species.
gllvmTMB fits such data. When the sample covariance of the responses has rank above
`K`, the Gaussian maximum exists in closed form (probabilistic PCA, Tipping and Bishop
1999), and gllvmTMB 0.7.1 reaches it: with 10 sites, 40 species and `d = 2` its
log-likelihood is -480.108097962 against a closed-form -480.108097961; with 3 sites
(sample covariance rank 2), 40 species and `d = 1` it is -83.293326066 against a
closed-form -83.293326066. Currently, use gllvmTMB for a Gaussian
model with `n_sites < p`, or a Laplace family.

## Use the O(p) path for large phylogenies

The dense Gaussian fit with a phylogenetic covariance is `O(p³)` and assumes
`n ≥ p`. For many species, use the O(p) phylogenetic fitter
[`fit_phylo_gaussian`](@ref), which scales linearly (≈ 0.8 ms per gradient at
p = 10,000) by never forming the dense `p×p` covariance.

## Binary data: watch for separation

With binary responses, a response that is all-0 or all-1 drives its intercept
to ±∞ (complete separation). `fit_binomial_gllvm` clamps the linear predictor
for numerical safety, but a non-convergence flag or an extreme intercept is a
sign to inspect that response.

The Binomial Laplace path bounds `η` to `±30`, and beyond that the objective is
flat. With the logit link, the shared Laplace core puts no further bound on `μ`
inside that range. Some routes that have their own likelihood code (for example
the covariate, constrained-ordination, mixed-family and phylogenetic fits) still
bound `μ` to `[1e-12, 1 − 1e-12]`; there each saturated misfit cell contributes
at least `log(1e-12) ≈ −27.6` to the log-likelihood instead of its true, more
negative value. A fit that sits on these bounds reports an optimistic
log-likelihood; check `fit.saturation` and `converged`.

### Quasi-separation: the two engines flag it differently

Quasi-separation (a response nearly separated by the latent variables) pushes a
loading towards infinity. GLLVModels.jl and `gllvmTMB` reach essentially the same
degenerate solution but report it differently:

| | GLLVModels.jl | `gllvmTMB` 0.7.0 |
|---|---|---|
| Convergence flag | `converged = false` | `convergence = 0` (converged) |
| Diagnostic | none beyond the flag; inspect the largest row norm of `fit.Λ` | runaway-loading warning (`max_loading`, relative size) |

In one measured case (seed 42, binomial traits) the log-likelihoods agree to 0.02 units
(Julia −5292.804, R −5292.786), with a largest loading of about 42 on the Julia
side and 44 on the R side. A Julia fit with `converged = false` and a very large
loading is therefore a likely quasi-separation, not necessarily an optimiser
failure, while R can report convergence for the same solution. When checking one
engine against the other, compare log-likelihoods, not the flags.

!!! note "Open"
    A Julia runaway-loading warning matching `gllvmTMB`'s, and whether the
    `converged` flag should match R here, are not decided. The flag is part of the
    parity contract and is the maintainer's call (#498).

See also: [Get started](quickstart.md) · [Response families](response-families.md) · [Reference](api.md).

## Loading StatsBase or MixedModels alongside GLLVModels breaks six verbs

GLLVModels.jl defines its own `confint`, `aic`, `bic`, `predict`, `fitted` and
`residuals`. It does not extend the StatsAPI generics of the same name, so if
you load another modelling package in the same session, Julia sees two
unrelated functions sharing one name and refuses to pick:

```julia
using GLLVModels, StatsBase

confint(fit, Y; method = :wald)
# WARNING: both StatsBase and GLLVModels export "confint";
#          uses of it in module Main must be qualified
# ERROR: UndefVarError: `confint` not defined
```

All six behave this way, and **`StatsBase` is not the only trigger** —
`MixedModels.jl` exports the same six, so the comparison workflow the README
suggests runs into it too. `DataFrames` and `Distributions` do not.

**The fix is to qualify the call:**

```julia
using GLLVModels, StatsBase

GLLVModels.confint(fit, Y; method = :wald)     # GLLVModels's interval machinery
GLLVModels.predict(fit, Y; type = :link)
GLLVModels.aic(fit)
```

Or import only what you need from the other package
(`using StatsBase: mean, sample`) so the names never collide.

Nothing is broken about the fit itself — this is a name-resolution problem, and
both functions remain reachable when qualified. The examples elsewhere in these
docs are written unqualified because they assume `using GLLVModels` alone.

!!! note "This is a known wart, not a design choice"
    Re-rooting these six onto the StatsAPI generics would remove the clash
    entirely and let generic ecosystem code work with a `GllvmFit`. That is an
    API change, so the present behaviour remains explicit and predictable.

The one genuinely deliberate name clash is `Multinomial`, which is documented
separately under [Response families](response-families.md) — always write
`GLLVModels.Multinomial()` for the family marker and `Distributions.Multinomial(...)`
for the count-vector law.

## Formula fits do not keep names, and `coef(fit)` varies by family

On the default `Normal()` route (`GllvmFit`), `pervar = true`
(`GaussianPerVarFit`), and every non-Gaussian `@formula` route (`GllvmCovFit`,
`*GroupedCovFit`, `OrdinalPerTraitCovFit`, `ZIPCovFit`, `ZINBCovFit`, and the
no-covariate family fits), `gllvm(@formula(...), ...)` discards the covariate
and factor-level names that `StatsModels` builds. `GLLVModels` does not define
`StatsModels.coefnames` on any fit type, and no fit stores `species_names` (the
long-format route sorts species and site keys without recording those labels on
the fit). Only the explicit `sources`, `grouping`, and `phylo = PrecisionPhy(...)`
formula routes store `fit.coefficient_names`.

In addition, `coef(fit)` returns a different subset of parameters depending on
the family for the same formula `y ~ 1 + x1 + g3` (`p` species, `q` covariate
columns):

- **`Normal()` (`GllvmFit`, `GaussianPerVarFit`):** returns length `p + q` — the
  `p` per-trait intercepts first (or 1 common intercept with `Σ_phy`), followed
  by the `q` shared covariate slopes.
- **Non-Gaussian with covariates (`Poisson()`, `Binomial()`, `Exponential()`,
  `NegativeBinomial()`, `Beta()`, `Gamma()`, `NB1()`, `BetaBinom()`,
  `Ordinal()` / `OrdinalLogit()`):** returns length `q` — the shared covariate
  slopes `fit.γ` only. Per-species intercepts are stored separately in `fit.β`.
- **`ZIPoisson()` and `ZINegBin()` with covariates:** returns length `2q` —
  `vcat(fit.γz, fit.γc)`, while per-species intercepts stay in `fit.βz` and
  `fit.βc`.
- **Non-Gaussian without covariates (`y ~ 1`):** one-part families return the
  `p` per-species intercepts `fit.β`; two-part / zero-inflated / hurdle
  families return `vcat(fit.βz, fit.βc)` (length `2p`); `Multinomial()`
  returns the empty `(K_cat - 1) × 0` matrix `fit.γ` (category intercepts stay
  in `fit.β`).

Because `GllvmFit` and `GllvmCovFit` do not keep the design or contrast schema
when covariates are present, `coef_table(fit, Y)` and `confint(fit, Y)` require
`X = X` explicitly and report positional labels (`beta[1]`, …, `gamma[1]`, …).
See the summary table in the
[General-model interface tour](tutorial.md)
for the complete per-family breakdown.
