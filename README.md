# GLLVModels.jl

[![Build Status](https://github.com/itchyshin/GLLVModels.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/itchyshin/GLLVModels.jl/actions/workflows/CI.yml)
[![Coverage](https://codecov.io/gh/itchyshin/GLLVModels.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/itchyshin/GLLVModels.jl)

Fast Generalised Linear Latent Variable Models (GLLVMs) in Julia, with a broad,
status-tracked GLM response-family surface.

A GLLVM asks which responses vary together. You measure several responses on the
same sites, individuals or species (for example, many species counted at many
sites, or several traits measured on many animals). The model finds a few hidden
shared patterns that explain how the responses move together, and keeps the
variation that is unique to each response separate. Optional parts add fixed
effects, phylogenetic structure and spatial structure.

It is written for ecologists, evolutionary biologists and statisticians who use
R packages such as `gllvm` and `gllvmTMB` and want a fast Julia engine. It is
an experimental, partial R-to-Julia bridge, not a drop-in copy of those
packages. Read the [development status](#development-status) before you rely on
a result, and the [docs](https://itchyshin.github.io/GLLVModels.jl/dev/) for
guides and a list of what can be fitted today.

> API may change before v1.0.

## Install

```julia
using Pkg
Pkg.add(url = "https://github.com/itchyshin/GLLVModels.jl")
```

Families such as `Poisson()` and `Normal()` come from Distributions.jl. If you
use them, also run `Pkg.add("Distributions")`.

## Quick start

```julia
using GLLVModels, Distributions, Random

# `using GLLVM` cannot resolve after the package rename. After loading
# GLLVModels, `GLLVModels.GLLVM` is a temporary deprecated source-level alias.

# Simulate the per-response-residual Gaussian model used for the R comparison
Random.seed!(0)
p, K, n = 20, 2, 200
Λ_true = randn(p, K); for i in 1:K, k in 1:K; if i < k; Λ_true[i, k] = 0; end; end
for k in 1:K; Λ_true[k, k] = abs(Λ_true[k, k]) + 0.5; end
ψ_true = 0.15 .+ 0.10 .* rand(p)           # one residual variance per response
y = Λ_true * randn(K, n) .+ sqrt.(ψ_true) .* randn(p, n)  # responses × sites

# Fit the matching diagonal-residual model
fit = fit_gaussian_pervar_gllvm(y; K = K)

# Inspect
fit.Λ                                 # estimated loadings (p × K)
fit.ψ²                                # residual variance of each response
fit.loglik                            # log-likelihood
fit.converged                         # necessary, not sufficient: for non-Gaussian K ≥ 2, also refit from several starts
```

This is the matrix-first companion to the ordinary R
[`gllvmTMB`](https://itchyshin.github.io/gllvmTMB/) teaching route:
`traits(...) + latent(...)` also implies
`Sigma = Lambda * Lambda' + Psi`, with one diagonal residual variance per
response. Julia stores responses in rows (`p x n`), whereas the R wide table
stores units in rows. `gllvm_tmb_wide(Y; d = 2)` is an experimental entry
for that R layout. It fits the Gaussian default of `gllvmTMB_wide`:
per-trait intercepts, `latent(d)` with the default unique variances, and
the residual SD fixed by gllvmTMB's Q7 rule. The `traits()` formula
left-hand side is not this function. The simpler `fit_gaussian_gllvm` route uses one shared
residual SD, so it is a restricted model and is **not** identical to this
per-response-residual teaching fit. The two packages have partial parity, not
a drop-in equivalence; use R for the richer formula-first documentation and
read its current limits before making a same-model or inference claim.

The published Gaussian speed benchmark is deliberately separate: it compares
the shared-residual closed-form special case against a matched R configuration.
Its speed numbers do not establish speed for this per-response route or for
non-Gaussian models.

## Confidence intervals

Three methods, matching the surface of R's `confint()` from the
`gllvmTMB` package. The per-response fit above does not have interval methods
yet, so this block fits the simpler shared-residual model to the same data and
passes the data matrix `y` to each call:

```julia
using GLLVModels, Random

Random.seed!(0)
p, K, n = 20, 2, 200
Λ_true = randn(p, K); for i in 1:K, k in 1:K; if i < k; Λ_true[i, k] = 0; end; end
for k in 1:K; Λ_true[k, k] = abs(Λ_true[k, k]) + 0.5; end
ψ_true = 0.15 .+ 0.10 .* rand(p)
y = Λ_true * randn(K, n) .+ sqrt.(ψ_true) .* randn(p, n)

fit_shared = fit_gaussian_gllvm(y; K = K)
GLLVModels.confint(fit_shared; y = y)                                 # Wald (default)
GLLVModels.profile_ci(fit_shared, "sigma_eps"; y = y)                 # profile likelihood
GLLVModels.bootstrap_ci(fit_shared; y = y, n_boot = 20, seed = 42)    # parametric bootstrap; use 1000 or more for real work
```

For complete Gaussian data with a known kernel and known observation variances,
the experimental, opt-in `calibrated_confset` method builds confidence sets for
covariance targets at supplied ranks. See the [confidence interval guide](docs/src/confidence-intervals.md#experimental-calibrated-confidence-sets).

## Prior-table adapter

The Binomial covariate Laplace route accepts named Normal or Student-t priors
on shared covariate coefficients and response-specific intercepts, optionally
together with one blanket loading ridge. Formula fits supply covariate names
from the model matrix; direct `fit_gllvm_cov` calls can supply
`coefficient_names` (otherwise names are `x1`, `x2`, …) and `response_names`
(otherwise names are `trait_1`, …). For wide matrices, response names follow
the rows of `Y`. The coefficient priors use normalized link-scale densities.
`ridge(lambda)` remains the unnormalized penalty
`0.5 * lambda * sum(abs2, Lambda)`. For the separate Gaussian prior-table
routes, including residual SD and named-source unique SD priors, see the
[prior guide](docs/src/priors.md).

```julia
using GLLVModels, Distributions, Random
using StatsModels: @formula
Random.seed!(42)
Y_binomial = Int.(rand(4, 40) .< 0.35)
x = randn(40)
priors = (;
    prior = ["normal(0,2.5)", "normal(0,1.5)", "ridge(4)"],
    class = ["fixef", "fixef", "loading"],
    coef = ["temperature", "species_a", "all"],
    dpar = ["mu", "mu", "mu"],
    scale = ["link", "link", "loading_coef"])
response_names = ["species_a", "species_b", "species_c", "species_d"]
fit = gllvm(@formula(y ~ 1 + temperature), Y_binomial, (temperature = x,);
            family = Binomial(), K = 1, priors = priors,
            response_names = response_names)
fit.loglik                                  # data-only marginal log likelihood
fit.prior_metadata.fixed_effect_penalty     # normalized Normal penalty
fit.prior_metadata.loading_penalty           # blanket loading ridge penalty
fit.prior_metadata.total_objective           # negative log likelihood + penalties
```

The `student_t(location, scale, df)` row uses a normalized Student-t density.
Prior-penalized `GllvmCovFit` objects retain resolved targets and penalty
components, and `confint` refuses to treat their curvature as calibrated
uncertainty. Refit without priors for ordinary likelihood intervals. The older
no-covariate `fit_gllvm(...; priors=loading_table)` adapter still accepts the
single loading-ridge row for compatibility.

## Choosing the outer optimizer

The ordinary Gaussian, Poisson Laplace, and shared-r NB2 fitters accept
`optimizer = :lbfgs` or `:bfgs`; the default `optimizer = nothing` preserves
their existing behavior. The default per-trait NB2 formula route accepts the
same choice without changing its dispersion model. Explicit choices run
directly, without the legacy Poisson/NB2 BFGS continuation. Inspect the actual
stages with `optimizer_info(fit)`. AGHQ, grouped covariance, and other nested
routes reject explicit selection. Profile and bootstrap intervals also reject
fits made with an explicit choice because their internal refits do not yet
forward it.

For a quick Poisson comparison, `Y` is a count matrix with responses in rows
and sites in columns. Omitting `optimizer` keeps the existing default policy;
select either supported solver explicitly and inspect the recorded method:

```julia
using GLLVModels

Y = [1 0 3 2 0 1 4 0 2 1 0 3;
     0 2 1 0 3 1 0 4 1 0 2 1;
     2 1 0 3 1 0 2 1 4 0 1 2]
fit_bfgs = fit_poisson_gllvm(Y; K = 1, optimizer = :bfgs)
fit_lbfgs = fit_poisson_gllvm(Y; K = 1, optimizer = :lbfgs)
optimizer_info(fit_bfgs)
optimizer_info(fit_lbfgs)
```

See the [tutorial](docs/src/tutorial.md) for a matched-start comparison and
convergence and likelihood checks.

```julia
using GLLVModels, Distributions

Y_count = [1 0 3 2 0 1 4 0 2 1 0 3;
           0 2 1 0 3 1 0 4 1 0 2 1;
           2 1 0 3 1 0 2 1 4 0 1 2]
K_count = 1
β_start = [0.1, -0.1, 0.2]
Λ_start = reshape([0.12, -0.06, 0.08], 3, K_count)

fit_lbfgs = fit_gllvm(Y_count; family = Poisson(), K = K_count,
    β_init = β_start, Λ_init = Λ_start, optimizer = :lbfgs)
fit_bfgs = fit_gllvm(Y_count; family = Poisson(), K = K_count,
    β_init = β_start, Λ_init = Λ_start, optimizer = :bfgs)
@show fit_lbfgs.converged fit_bfgs.converged
@show fit_lbfgs.loglik fit_bfgs.loglik
optimizer_info(fit_lbfgs)
optimizer_info(fit_bfgs)
```

Both fits use the same count matrix, family, latent rank, and supplied starting
values, so this compares optimizer paths without changing the model. Compare
their convergence flags and likelihoods; different local optima remain possible.

## Why

GLLVMs decompose a multivariate response into a low-rank latent factor
structure plus optional fixed effects, observation-level random effects, and
phylogenetic / spatial random effects. The Gaussian case has a closed-form
marginal:

```
y[t, s] = X[t, s, :]'β + Λ_B η_B[s][t] + ε[t, s]
```

with η_B i.i.d. standard Gaussian, ε i.i.d. Gaussian with variance σ_eps².

`GLLVModels.jl` exploits the closed-form Gaussian marginal:

```
y_s ~ N(X_s β, Λ_B Λ_B' + diag(d_total))
```

— solving directly via SVD (PPCA closed form) when possible, otherwise
warm-starting LBFGS with the PPCA initialisation. Per-iteration cost is
O(p K² + K³) via the Woodbury identity (instead of O(p³) for generic
Cholesky). On our published Gaussian closed-form profile grid that path runs
**median 265.1× faster (range 161–698×)** than the R `gllvmTMB` engine on the
same problem, with answers agreeing to at
least six significant digits (worst case across our benchmark grid:
`|Δ logLik| = 2.3e-07`, `Σ_y` relative Frobenius `4.4e-05`; see
[Benchmarks](https://itchyshin.github.io/GLLVModels.jl/dev/benchmarks)).

That range describes the **Gaussian closed-form path only**, where GLLVModels.jl
uses a closed-form marginal and R uses a TMB Laplace approximation — an
algorithmic difference, not a language one. Non-Gaussian families use a dense
Laplace on both sides and the measured factors are far smaller (Gamma ≈ 1.6×,
zero-truncated Poisson ≈ 2.2×). Do not read the headline as a general claim
about the package; the Benchmarks page opens with the same warning.

## Comparison to MixedModels.jl

> **Loading both in one session breaks six verbs.** GLLVModels.jl and MixedModels.jl each
> export `confint`, `aic`, `bic`, `predict`, `fitted` and `residuals` as unrelated generics,
> so the bare names become ambiguous. Qualify the call (`GLLVModels.confint(...)`) — see
> [Common pitfalls](https://itchyshin.github.io/GLLVModels.jl/dev/pitfalls).

`MixedModels.jl` is the canonical Julia engine for linear mixed models
with sparse random-effect design matrices. `GLLVModels.jl` solves a
*different* model class — reduced-rank latent factors. Use:

| Model | Engine |
|-------|--------|
| `(1 | site)` random intercept, no latent factors | MixedModels.jl |
| GLLVM with K ≥ 1 latent factors | GLLVModels.jl |

## Features

- Closed-form Gaussian marginal log-likelihood (no Laplace approximation)
- One-part GLM response families via a Laplace marginal: Poisson, negative binomial
  (NB2 and NB1, linear variance), Binomial / Bernoulli, beta-binomial
  (overdispersed binomial), Beta, Gamma, Exponential, Ordinal (logit or probit only),
  Tweedie, Student-t (heavy-tailed continuous, fixed finite positive `ν` or estimated
  degrees of freedom with `StudentTFamily()`; outlier-robust
  alternative to Gaussian, `family = StudentTFamily(ν)`), Conway–Maxwell–Poisson
  (under- or over-dispersed counts, `family = COMPoisson()`; marker `ν` is a
  tag payload, always estimated)
- Grouped Tweedie has explicit fixed-common, shared-estimated and per-species
  estimated power controls; these are distinct models, with separate parameter
  counts. Full R0.7.0 Core + AGHQ parity remains under validation.
- Heteroscedastic Gaussian with per-species variance (`fit_gaussian_pervar_gllvm`),
  including explicit full-rank fixed-effect designs profiled by GLS. The development
  `fixed_residual_sd` option separates a supplied residual scale from estimated
  unique variances. `gllvm(...; family=Normal(), pervar=true)` exposes the complete
  formula mean design. AGHQ requests retain exact Gaussian/Laplace with explicit
  fallback provenance; bridge and interval parity remain unverified.
- Per-species / grouped dispersion (`disp.group`) for NB2, NB1, Beta, beta-binomial,
  Gamma, and Tweedie via the `_grouped` drivers — per-species is the `fit_gllvm`
  default for NB1, Beta, and beta-binomial (`family = NB1()`,
  `family = BetaBinom()`), matching gllvmTMB. For NB2, per-species `r` is the
  default through `gllvm(@formula(...))` and the R bridge, while bare
  `fit_gllvm(Y; family = NegativeBinomial())` fits one shared `r`; pass
  `disp_group = :species` for per-species `r`. Delta-lognormal and Delta-Gamma
  likewise default to per-species dispersion (`disp_group = :species`); shared
  dispersion remains available via `disp_group = :shared`
- Two-part / mixture families: Delta-lognormal, Delta-Gamma, Hurdle-Poisson,
  Hurdle-NB, Beta-hurdle, and ordered-beta via `family = DeltaLogNormal()` /
  `DeltaGamma()` / `HurdlePoisson()` / `HurdleNB()` / `BetaHurdle()` /
  `OrderedBeta()` on `fit_gllvm` (no-X; Delta marker `σ`/`α`, Hurdle-NB `r`,
  Beta-hurdle `φ`, and Ordered-beta `c0`/`c1`/`φ` are tag payloads;
  `HurdlePoisson()` is empty), plus named drivers; ZIP, ZINB, ZIB
  (zero-inflated binomial)
- Variational (VA / ELBO) estimator alongside Laplace, with VA-based SEs
- Ordination trio: unconstrained, concurrent (`num.lv.c`), constrained / RRR (`num.RR`)
- Fixed effects (X β), including fixed-zero coefficient masks for shared
  Gaussian and non-Gaussian covariates; species-specific covariates, fourth-corner
  trait–environment interactions, fixed and random community row effects,
  quadratic response
- A Tables.jl prior-table adapter for named Normal/Student-t response
  coefficients plus an optional blanket Binomial loading ridge on the
  covariate Laplace route; legacy no-covariate loading-ridge tables remain
  supported.
- Phylogenetic random effects (with user-supplied Σ_phy) — and a phylogenetic
  GLM fit (`fit_phylo_glm`) for non-Gaussian families via an augmented-state
  joint Laplace
- SPDE / Matérn spatial latent field, with kriging prediction
- Offsets, response-missing masks for GLM Laplace rows and for the ordinary
  and per-species Gaussian fitters (a `missing` entry in `Y` derives the mask),
  Dunn–Smyth residuals, AIC / BIC,
  `predict` / `getLV` / `ordination`, and an `@formula` front-end
  (wide formula tables require one row per site, including intercept-only fits;
  an empty table is allowed when there are no covariates)
- Automatic latent-dimension selection: omitting `K` from `fit_gllvm(Y;
  family)` sweeps `K` (guarded against non-converged, non-improving, and
  runaway fits) and returns the chosen fit with a one-line message; call
  `select_lv` directly for the full per-`K` comparison table
  (`Kmax`, `criterion = :bic_sites` default). See the tutorial's
  "Choosing the number of latent dimensions" section — the chosen `K` is
  an estimate, not ground truth, and downstream intervals are conditional
  on it.
- Structured latent-rank selection: use `select_lv(Y, sources; ranks, criterion)`
  to compare named covariance-source ranks and inspect candidate fits and scores.
  The [rank selection tutorial](docs/src/rank-selection.md) walks through Gaussian
  and grouped binomial examples, response masks, and blocked selection
  for Poisson, right-censored Poisson, zero-inflated Poisson, hurdle Poisson,
  hurdle Beta, grouped binomial counts, and replicated Lognormal,
  Exponential, and Student-t responses with missing measurements.
  It also describes blocked selection for complete NB2 counts and rank
  selection for mixtures of Gaussian, Poisson, Exponential, and
  Bernoulli logit traits. Further examples cover mixtures of Gaussian
  measurements, Poisson counts and Gamma amounts, and Gaussian or Poisson
  paired with NB2 count traits.
- Wald / profile / bootstrap CI routes across scalar-dispersion GLM, grouped
  NB2/NB1/Beta/Gamma/Tweedie, per-trait ordinal, and two-part families;
  bridge-only edge rows remain status-gated before promotion, and the R bridge
  still refuses intervals for per-trait ordinal fits
- Predictor-informed latent-score effect CIs target `B_lv = Lambda * alpha_lv'`
  for admitted ordinary Gaussian, Poisson, NB2, Binomial, Beta, Gamma, and
  shared-cutpoint Ordinal fits; profile-likelihood calls can be limited to
  selected entries of `vec(B_lv)` with `profile_indices`
- PPCA closed-form initialisation
- Structure-aware Cholesky (Woodbury for Λ Λ' + diag)
- EM-FA solver as an alternative to LBFGS

Poisson, NB2, Binomial, Beta, and Gamma use analytic Laplace outer gradients by
default on plain no-mask/no-offset fits, with finite-difference fallback. The
remaining sparse-Cholesky / CHOLMOD paths stay conservative until their analytic
gradients clear the same runtime accuracy gate; the VA estimator adds analytic
inner and envelope-theorem outer gradients.

Truncated NB2 accepts explicit `disp_group=:species` through `fit_gllvm` and
intercept-only wide/long formulas. Its default remains shared dispersion;
partial grouping and site covariates remain unsupported.

The truncated-Poisson R→Julia bridge rejects fractional, non-finite, or
inexactly representable counts before fitting; it never rounds the response.

## Development status

This section keeps the project's internal status notes. They describe what has
and has not been checked against R. They are not needed to run the Quick start.

### Grouping, precision and phylogenetic routes

Development grouping route: `fit_gllvm(Y; grouping=[GroupingTerm(:unit;
mode=:indep)], unit=labels)` jointly fits shared effects for Gaussian and the
four named non-Gaussian families. Formula
routing, interval diagnostics, full fixed-effect `vcov` and structured summaries are described in
[Joint named grouping models](docs/src/grouped-models.md). Full Destination B
qualification remains in progress. The explicit Gaussian `phylo=PrecisionPhy`
route supports precision-only fits and a bounded joint independent-grouping
model; source-specific covariance and full-marginal interval diagnostics remain
separate from frozen-R admission and recovery evidence.
GLLVModels.jl remains an experimental partial R-to-Julia bridge, not 0.7 parity.
Precision-only fitting and the joint grouping route offer `residual_mode=:shared`
(one residual variance for all traits) alongside the unchanged trait-specific default.
Eligible independent Gaussian grouping models also have an explicit
`grouped_gaussian_variance_profile(Y, fit; term=:unit, trait=1)` route;
inspect its status and limitations in the grouping guide before using endpoints.
The explicit Julia multivariate precision route is documented in the
[development bridge guide](docs/src/precision-bridge-development.md);
public R `phylo_rr` admission is still closed. The named Julia twin of R's bare
Gaussian `phylo_latent(species, d = K)` is `fit_phylo_latent_gllvm(Y, species;
d, tree)` (species matched by label; paired R and Julia receipts at gllvmTMB
P1; promotion pending).

### Fixed-covariance source models

`fit_gaussian_sources(...; sigma_eps_fixed=s)` also supports a specified positive
residual SD; omitted means it is estimated. Fixed coordinates are excluded from
`dof`, gradients and Hessians. This does not establish full source-model parity.

Use `gllvm(:(y ~ 1 + phylo_latent(group, vcv=K, d=1) + latent(group, d=0)),
Y, data; kernel_env=(K=K,), kernel_labels=labels, sigma_eps_fixed=known_sd)`
for trait intercepts and two sources on the same grouping column. Here `labels`
follow the matrix row order. With one measurement per group, use a known
positive observation SD for this rank-zero ordinary term. A phylogenetic pair
also accepts `d = "auto"`.
For a supplied animal relationship matrix, use
`animal_latent(group, A=K, d=1)` with numeric ranks, or use `d = "auto"` in
`0 + trait | group` terms for complete Gaussian responses with BIC. Supply a
positive fixed observation SD for one measurement per group, or omit it
to estimate a common observation SD with repeated measurements.
Gaussian–NB2 and Gaussian–Gamma–NB2 mixtures support BIC and
whole-group blocked CV with repeated measured Gaussian responses and an
estimated Gaussian observation SD. Use `missing` for unmeasured cells.
With complete Gaussian responses, quoted `animal_indep`, `animal_dep`,
`phylo_indep`, and `phylo_dep` also accept fixed labelled matrices. Use them
alone or pair them with ordinary `latent` to choose that term's rank.
Quoted Gaussian formulas also accept two named `kernel_latent` terms
on a common grouping with fixed positive `sigma_eps_fixed`. Use numeric
`d` for fixed ranks or `d = "auto"` with named candidates, `criterion`
and `folds`. For supported Gaussian blocked CV, `gaussian_restarts=true`
opts into training-only restarts, including a fixed positive companion rank. In the explicit source API,
`count_restarts=true` enables bounded restarts for the supported NB1 and
zero-inflated NB2 layouts. `nb1_restarts=true` remains available for NB1.
`delta_restarts=true` enables one bounded restart for masked `DeltaGamma` blocked CV
(the `(phy = 1, tip = 0)` candidate only); it cannot be combined with the other restart options.
See the [paired R and Julia examples](docs/src/rank-selection.md).

Local development candidate: `SourceCovariance` and `fit_gaussian_sources`
represent fixed covariance among source nodes with explicit observation-to-node
projections. Targeted numerical checks and six retained comparisons with R
0.7.0 pass. This evidence is limited to those fixed Gaussian source models;
explicit-source Gaussian formulas support fixed predictors with a complete mean
design. R bridge support, calibrated uncertainty and performance improvements
remain unverified. See the structured-dependence guide for covariance axes
and the nearly singular unique-variance case.

### Benchmark wording corrections

Corrected 2026-08-25: this previously read "matched to 1e-7 in log-likelihood
and 1e-5 in Σ_y". Both bounds are exceeded by the package's own published
table — worst case 2.343e-07 and 4.424e-05 respectively. The benchmarks page
was already accurate; the summary here was not.

Corrected 2026-08-26: the speedup claim in the same sentence read "often
10-100× faster". Every cell in the package's own wall-clock table is between
161× and 698×, so no measured cell fell inside the advertised range — it
understated the repo's own data. The 2026-08-25 pass fixed the agreement
bounds and left the neighbouring clause untouched.

### Poisson AGHQ candidate

`fit_poisson_gllvm(Y; K=2, aghq=5)` opts into unpenalized adaptive quadrature
for an ordinary log-link Poisson latent block. Default fits remain Laplace.
Inspect `fit.integration` for actual integration, fallback reasons and retained
attempts. Inference uses the fitted frozen-node objective; full Stage 1a parity,
recovery and coverage remain unverified. See the quickstart for controls and limits.

`fit_binomial_gllvm(Y; K=2, N=trials, aghq=5)` also exposes an ordinary
binomial candidate with logit, probit or cloglog link. Trials, masks and offsets
are retained for inference and postfit methods. `predict` returns probabilities;
`simulate` returns counts. The original five-node binomial comparison currently
fails both-engine convergence and the likelihood gate; do not infer full parity.

`fit_gaussian_gllvm(Y; K=2, aghq=3)` adds the shared-residual-SD Gaussian
candidate. Default fitting remains the exact Gaussian marginal with zero mean;
use `X[p,n,q]` for fixed effects. Recorded masks, offsets and fixed-zero
coefficients carry through prediction and inference. Gaussian AGHQ uses a real
outer quadrature fit, even though the exact marginal is available as a check.
Its interval objective is the fitted frozen-node surrogate. See the quickstart
for an executed example; this does not establish the whole parity programme.

## Citation

If you use `GLLVModels.jl` in published work, please cite:

> Nakagawa, S. (2026). GLLVModels.jl: Generalised Linear Latent Variable Models in
> Julia. <https://github.com/itchyshin/GLLVModels.jl>

## License
