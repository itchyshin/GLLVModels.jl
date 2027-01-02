# Capability parity with gllvmTMB

```@raw html
<div class="gllvm-route gllvm-route--evidence">
  <div>
    <span class="gllvm-route__eyebrow">What works in both packages</span>
    <p>Use this page to see which R workflows have a documented Julia counterpart, and which do not.</p>
  </div>
</div>
```

Can you fit the same biological model in Julia as in R? Start with the response
family, then check the model structure and the summaries you need. A fitter
available directly in Julia may not be available through
`gllvmTMB(..., engine = "julia")`, and similar function names can describe
different models or parameter scales.

Use the tables below to choose a model, and the R bridge section to check
whether you can call it from R. For help choosing a first analysis, see
[Choose R, Julia, or the bridge](choose-r-julia-bridge.md).

GLLVModels.jl is a Julia companion to R's `gllvmTMB`. On the shared Gaussian
and phylogenetic examples, its point estimates and likelihoods agree to **at
least six significant digits**. The largest measured differences on that grid
are `|Δ logLik| = 2.343e-07` and a relative Frobenius difference of
`4.424e-05` for `Σ_y`; this is close agreement, not machine precision.

This page is a **capability overview**: it shows which `gllvmTMB` workflows
have a documented Julia counterpart and which do not. For *speed* comparisons see
[Comparison](comparison.md) and [Benchmarks](benchmarks.md).

Legend: ✅ available · 🔨 in progress · ⬜ planned · ⚡ GLLVModels.jl advantage.

## How closely do the results agree?

"Parity" on this page means agreement in small, controlled examples
(`p ≤ 5` responses, `n ≤ 150` observations). It does not yet mean that a full
workflow will give the same result end to end. **First-order** comparisons
(log-likelihood at each optimum and agreement when evaluating the same model)
exist for five paired families: Gaussian, Poisson-log,
Binomial-logit, Beta-logit, and NB2-log. **Second-order** results
(standard errors, the fixed-effect `vcov` block, Wald CI endpoints) now cover
about 15 examples, each checked against a numerical tolerance the maintainer
signed off on 2026-09-05. As
with the first-order comparisons, each package is still evaluated at its own
optimum, not at identical parameter values; see "Matched-parameter
comparison" below. **Realistic-size examples** (p ∈ {20, 50}, n ∈ {500,
2000}) have also been checked, for three families (Gaussian, Poisson, and
negative binomial): all 12 example cells passed their tolerance, merged
2026-09-06. This check does not
cover every family, and the receipts themselves say this specifically is not
a completed-parity claim. **Interval
*coverage* is not part of parity**. It is a separate Julia-only diagnostic
study. Empirical undercoverage there is a finding, not a calibrated-coverage
certificate and not an R↔Julia
comparison. R's own 0.7.1 interval claim is based on three fixed Wald
examples; the prior total-variance “0.94 coverage floor” wording was
withdrawn.

### Standard errors and confidence intervals

**True second-order parity is not established.** A broader set of small
examples, plus a twelve-cell check for three families at realistic size,
still falls short of showing that standard errors and intervals agree across
every family and every data shape.

**Matched-parameter comparison is incomplete.** The available comparisons
evaluate each package at its own optimum. In a five-example pilot, Gaussian,
Poisson, and binomial-logit agreed at parameter values estimated in R.
Beta-logit and NB2-log are still not compared at matching parameter values,
but the reason has changed: GLLVModels.jl's bridge now defaults to a
per-trait dispersion route for these two families, the same structure R
uses by default, so the earlier mismatch (R using one dispersion value per
trait while Julia used one shared value) no longer applies as a technical
block. The maintainer instead decided, on 2026-09-15, to keep
matched-parameter comparison permanently out of scope for these two
families' default examples rather than promote it from a test-code fix alone.
This pilot is useful evidence, not a complete matched-parameter comparison.

The comparison starts from **R workflows and checks their Julia counterparts**,
using `gllvmTMB` 0.7.0 as the fixed reference. It does not check every Julia
workflow against R. At that reference point, 62 R exports
have no Julia counterpart and 91 Julia exports have no R counterpart; three
matches remain ambiguous. These counts describe the comparison, not a promise
to implement every unmatched function here.

**Profile intervals for derived quantities.** `confint(fit, y; method = :profile)`
is refused for `communality`, `rho`, `proportion` and `icc` (also spelled
`repeatability`), as gllvmTMB withdraws all four at its P1 reference. The `icc`
refusal was added under the maintainer ruling on
[issue 827](https://github.com/itchyshin/GLLVModels.jl/issues/827) (25 Oct 2026).
The reasons differ in R: the former `icc` profile estimated only a
diagonal-companion ratio, while the other three await an exact constraint solver. The
Julia refusal matches R's outcome, not its mechanism. `:wald` and `:bootstrap`
remain available for all four.

**Tweedie intervals.** gllvmTMB's Tweedie standard errors include the uncertainty of
the estimated power. Wald and profile intervals here hold the power at its estimate, and
there is no interval for the power. gllvmTMB estimates one power per trait. Its model with
trait intercepts and `latent(..., unique = FALSE)` is
`fit_tweedie_gllvm_grouped(Y; K, power_group = :species)` here: the estimates and the
log-likelihood agree, and the Wald intervals here are narrower for `beta`, `Lambda` and
above all `phi`. `fit_tweedie_gllvm` and the default `fit_tweedie_gllvm_grouped` share one
estimated power across traits. That is a different model, so neither its fit nor its
intervals should be compared with such a gllvmTMB fit (see
[Tweedie power contracts](tweedie-power.md)). For sizes and for the bootstrap alternative
see [Confidence intervals](confidence-intervals.md).

### A separate frozen-reference check

Apart from the comparisons above, a fixed set of harder example datasets is
also run against one frozen copy of `gllvmTMB` (commit `b4d5fee6`, version
0.7.0) as an early-warning check, not a parity claim: the reference version
never moves, so a failure here can also mean the Julia side changed, rather
than that either package is wrong. Three examples in that fixed set still
fail as written and are treated as known hard cases, sometimes called
"holdouts": a negative-binomial model whose overdispersion estimate drifts
toward the edge where the model is indistinguishable from a plain Poisson
count model, a Student-t model, and a truncated negative-binomial model. The
most recent run of all three was 2026-09-24; this gap remains open. A fix
merged 2026-09-25 restarts negative-binomial fits that stall at that
Poisson-like edge and raised several fits that used to stop early, but the
negative-binomial holdout case is a deliberately hard example and is not
resolved by that fix.

### Matching functions does not establish matching analyses

Completing a feature inventory does not establish true parity. True parity
still needs comparisons of uncertainty, realistic-size examples, real-data
workflows, and grouping-level pairing. Do not infer that R workflows run
identically through Julia from a completed inventory.

### Bridge scope (what `engine = "julia"` is)

The bridge sends a subset of cross-sectional reduced-rank models **from R to
Julia** through JuliaCall. It supports 11 families, with unit-level
`latent(d=K)` terms or no latent factors. It does not cover phylogenetic,
spatial, animal, kernel, or integrated species-distribution (iSDM) structures,
the full `traits()` formula grammar, all mixed-family combinations, or
`column_coef` and slope models. The detailed restrictions appear below.

### What parity does not mean

Parity on this page is agreement between the two packages on the compared
examples. It does not mean:

- that a whole analysis gives the same answer end to end. Agreement is
  measured on small, controlled examples (`p ≤ 5`, `n ≤ 150`), plus
  realistic-size checks for Gaussian, Poisson, and negative binomial models
  only;
- that the packages agree at the same parameter values. Each package is
  evaluated at its own optimum;
- that standard errors and intervals agree for every family and data shape;
- that intervals have correct *coverage*, meaning that they contain the true
  value at the stated rate across repeated datasets. Coverage is a separate
  Julia-only study;
- that matching function names mean matching models. Similar names can
  describe different models or parameter scales, and a complete function
  inventory does not compare analyses;
- support for all `gllvmTMB` 0.7.1 functions and formula combinations,
  including `column_coef` and slopes, or for spatial and slope models through
  the R bridge;
- that every Julia workflow has an R counterpart or runs through R. The
  comparison starts from R workflows and checks their Julia counterparts;
- agreement for model extensions outside the compared examples, or with newer
  R versions across the full comparison set. The fixed reference remains
  0.7.0, with individual exceptions identified below;
- agreement of fitted values, predictions, and residuals, or recovery of known
  simulated parameters;
- that the frozen-reference check is a parity result. It is an early warning
  against one fixed copy of `gllvmTMB`.

### Capability differences

Six areas differ from the R package or remain incomplete: spatial models with
dependent trait effects (`spatial × dep`), latent-variable intervals for the
phylogenetic Model A, multinomial models, broad simulation validation,
adaptive Gauss–Hermite quadrature (AGHQ), and mixed-family models. Obtaining
point estimates for a supported mixed-family model through the bridge does
not establish agreement for its uncertainty or for other family combinations.

## Response families

| Family | GLLVModels.jl | Notes |
|--------|:---:|-------|
| Gaussian | ✅ | closed-form marginal |
| Binomial (Bernoulli / counts) | ✅ | logit / probit / cloglog |
| Beta-binomial | ✅ | overdispersed binomial; `fit_beta_binomial_gllvm`; `BetaBinomial(N, μφ, (1−μ)φ)`, precision `φ` matches gllvm family 15; `φ→∞ ⇒ Binomial` |
| Poisson | ✅ | log link |
| Negative binomial (NB2) | ✅ | size `r` jointly estimated; `Var = μ + μ²/r`. **gllvm uses dispersion `φ = 1/r`** (`Var = μ + μ²φ`) — see the bridge map below |
| Negative binomial (NB1) | ✅ | linear variance `Var = μ(1+φ)`; matches gllvm `negative.binomial1` (same `φ`) |
| Beta | ✅ | precision `φ` (matches gllvm) |
| Ordinal (cumulative) | ✅ | logit + probit links (`link=ProbitLink()` matches gllvm's default cumulative-probit); `P(y≤c)=F(τ_c−η)` convention verified == gllvm; `fit_ordinal_gllvm()` keeps the shared-cutpoint Julia route, while `fit_ordinal_gllvm_pertrait()` and the R bridge use trait-specific cutpoints for native `gllvmTMB` parity |
| Gamma | ✅ | shape `α` |
| Delta-lognormal | ✅ | first two-part family. In an intercept-only R–Julia comparison with gllvmTMB 0.7.1, the log-likelihood difference was about `1.5e-8` (relative difference `1.7e-11`) when `predictor = :shared` and `disp_group = :species`: one shared linear predictor and one residual scale per trait. |
| Delta-Gamma | ✅ | occurrence Bernoulli × positive Gamma (log-link mean). In the corresponding intercept-only comparison, the log-likelihood difference was about `7.5e-10` (relative difference `8.3e-13`) under the same settings. |
| Hurdle (Poisson / NB) | ✅ | occurrence Bernoulli × zero-truncated Poisson / NB2; `fit_gllvm(Y; family = HurdlePoisson())` / `HurdleNB()`; the marker's `r` value does not fix the fitted dispersion. Available in Julia; no matching family in the reference R package |
| Zero-inflated (ZIP / ZINB / ZIB) | ✅ | structural zero × Poisson / NB2 / Binomial; zero-inflation intercept-only (Λ_z = 0) so the coupled-zero cross-term drops out |
| Ordered-beta | ✅ | proportions / cover with point masses at 0 and 1; `fit_gllvm(Y; family = OrderedBeta())`; the marker's `c0`, `c1`, and `φ` values do not fix the fitted parameters. Available in Julia; no matching family in the reference R package |
| Beta-hurdle | ✅ | occurrence Bernoulli × positive Beta; `fit_gllvm(Y; family = BetaHurdle())`; the marker's `φ` value does not fix the fitted precision. Available in Julia; no matching family in the reference R package |
| Exponential | ✅ | positive continuous, `Var = μ²` (Gamma with shape α=1) |
| Tweedie | ✅ | compound Poisson–Gamma (1<p<2); `fit_tweedie_gllvm`, Dunn–Smyth density series |
| Conway–Maxwell–Poisson | ✅ ⚡ | under- or over-dispersed counts; `fit_gllvm(Y; family = COMPoisson())`; `ν` is always estimated rather than fixed by the marker's value. Available in Julia; no matching family in the reference R package |

## Model structure

| Capability | GLLVModels.jl | Notes |
|-----------|:---:|-------|
| Latent-variable ordination (loadings) | ✅ | any `K`; canonical SVD rotation |
| Fixed-effect covariates (`Xβ`) | ✅ Gaussian · ✅ non-Gaussian (GLM families) | Shared site-X: Poisson/Binomial via `fit_gllvm_cov`; NB2/NB1/Beta/Gamma public/bridge default via `fit_*_gllvm_grouped_cov` (per-trait φ/α + shared `γ`; NB1 = `fit_nb1_gllvm_grouped_cov`); Ordinal via `fit_ordinal_gllvm_pertrait_cov` (per-trait cutpoints τ₁=0 / K−2 + shared `γ`; checked against R's `ordinal_probit`). Shared-dispersion + X remains `fit_gllvm_cov` where that path exists (incl. shared-φ NB1 opt-in). Gaussian `β_fixed` / non-Gaussian `γ_fixed` zero masks supported. |
| Between / within (multilevel) | ✅ Gaussian | `fit_twolevel_gaussian` (repeated observations per unit, grouped by `individual`). `K_W` and `has_diag` in `fit_gaussian_gllvm` do not give this split: with one column of `Y` per unit, only the sum of the two tiers is identified (see [Model](model.md), Identifiability) |
| Phylogenetic random effect | ✅ ⚡ | fast **O(p)** sparse path, benchmarked to p = 10⁴ |
| Animal model (relatedness / GRM) | ✅ Gaussian | `relatedness_cov`, via the `Σ_phy` input |
| Spatial (Matérn / exponential) | ✅ Gaussian | `spatial_cov`, via the `Σ_phy` input |
| Structured dependence × non-Gaussian | ✅ phylo · 🔨 spatial-latent / animal | phylogenetic GLM (`fit_phylo_glm`, augmented-state joint Laplace); SPDE / Matérn spatial latent field (`fit_spde_latent_gllvm`) for the non-Gaussian GLLVM; broader spatial and animal-model support remains incomplete |
| Random slopes `(1 + x \| g)` | 🔨 | this formula syntax is not yet supported |
| Per-species / grouped dispersion (`disp.group`) | ✅ all 5 dispersion families | `fit_{nb,beta,gamma,nb1,tweedie}_gllvm_grouped(Y; K, group)` give each species (or group) its own dispersion; reduces exactly to the shared fit at `G=1`. **gllvm's default is per-species** dispersion, so for parity route Julia through a grouped fitter with `group = 1:p` (or set gllvm `disp.formula = ~1` for the shared model) |
| Row effects (fixed **and random**) | ✅ | fixed per-site intercepts (`fit_roweffect_gllvm`) **and** random `ρ_s ~ N(0, σ_row²)` (`fit_row_random_gllvm`, CRAN `gllvm` `row.eff = "random"`; gllvmTMB has no row-effect argument); `σ_row→0` reduces exactly to no-row-effect |

## Post-fit & inference

| Capability | GLLVModels.jl | Notes |
|-----------|:---:|-------|
| `getLV` / `getLoadings` / `rotation` | ✅ | all families |
| `predict` / `fitted` | ✅ | all families (ordinal adds `:prob` / `:class`). Some `predict` methods (for example Exponential, Tweedie, the covariate fits) compute the response from `η` clamped to [-30, 30] (with the identity link the covariate, ordination, quadratic, fourth-corner, row-effect, Tweedie and Exponential methods do not clamp); gllvmTMB returns the unclamped inverse link, so the two differ only when `abs(η) > 30`. The docstring of each method that clamps says so |
| `residuals` (Dunn–Smyth + Pearson) | ✅ | all families |
| `simulate` (parametric draw from a fit) | ✅ selected non-Gaussian | `simulate(fit, n)` for scalar-mean GLM-style fits and Tweedie; `simulate(fit, X)` for covariate fits. Two-part bootstrap CIs use internal samplers, but public `simulate` methods are not universal. |
| `aic` / `bic` / `show` | ✅ | all families; direct [`fit_gaussian_gllvm`](@ref) without `X` and without a phylogenetic or animal block omits `p` trait intercepts from `dof` (ΔAIC = `2p`, and ΔBIC = `p·log(n)` for the same `n`, vs gllvmTMB at matched logLik — [#1434](https://github.com/itchyshin/GLLVModels.jl/issues/1434), the [`fit_gllvm`](@ref) route with `family = Normal()` counts them). Variational fits (`fit_*_gllvm_va`) show the ELBO, a lower bound on the logLik; `aic` / `bic` warn on them, where gllvmTMB stops with an error; `gllvm_anova` refuses them |
| Σ_y / communality / correlation / phylo signal H² | ✅ Gaussian | report-ready extractors |
| Confidence intervals (Wald / profile / bootstrap) | ✅ scalar/grouped · ✅ per-trait ordinal (native only) | Gaussian, scalar-dispersion GLM families, grouped-dispersion NB2/NB1/Beta/Gamma/Tweedie (grouped Tweedie: Wald and profile hold the power at its fitted value; the bootstrap estimates it again if the fit did), the two-part families, shared-cutpoint ordinal, and per-trait ordinal (`OrdinalPerTraitFit`, `OrdinalPerTraitCovFit`) via native `confint(fit, Y; method=…)`; the R bridge still refuses per-trait ordinal CIs; bootstrap is thread-parallel |
| Ordination biplot | ✅ | |

!!! note "Structured dependence fits (pilot: `fit_phylo_dep_gllvm`)"
    The rows above describe the standard trait × site GLLVM routes and scalar GLM
    families. Fits that carry an explicit tree, kernel, or mesh use overlapping but
    not identical post-fit surfaces. As a documented pilot, `fit_phylo_dep_gllvm`
    (tips × sites Gaussian row-phylogeny) supports `predict`, `fitted`, `residuals`,
    `getLV`, `loglikelihood`, `aic`, and `coef` on the same call patterns as
    [`GllvmFit`](@ref). `predict`, `fitted`, `residuals`, and `getLV` leave out the
    phylogenetic row effect, so the residuals of a tip need not be centred at zero.
    `confint`, `vcov`, and `stderror` need the `Σ_phy` of the fit
    again, as in `confint(fit, Y; Σ_phy = Σ_phy)`; without it they raise an
    `ArgumentError`. Public `simulate` is refused while a phylogenetic loading
    block is active. Kernel, SPDE, phylogenetic-GLM, and remaining tree fit types
    are not yet catalogued here.

## Interface

| Capability | GLLVModels.jl | Notes |
|-----------|:---:|-------|
| Matrix-level fit API | ✅ | `fit_gllvm(Y; family, K, …)` |
| `@formula` front-end | ✅ fixed effects (wide + long) · 🔨 rest | `gllvm(@formula(y ~ 1 + x), Y, data; …)` and `gllvm(@formula(y ~ 1 + x), long; species, site, …)`; random slopes, `traits()`/`phylo()`, categoricals deferred |
| `traits()` / `phylo()` formula terms · random slopes `(1+x\|g)` | 🔨 | these formula terms are not yet supported |

## How much faster are the measured fits?

⚡ Large per-fit speedups on the **Gaussian closed-form path**, and an O(p)
phylogenetic gradient benchmarked to p = 10,000.

!!! warning "Read the published grid, not the headline"
    The grid published in these docs ([Benchmarks](benchmarks.md)) measures
    **161.2×, 185.3×, 194.9×, 335.3×, 398.8×, 698.1×** — median **265.1×**.

    A `~340×` figure elsewhere is attributed to a different Gaussian and
    phylogenetic grid whose results are not published here. That figure remains
    unverified; use the six published measurements above.

    Agreement is **at least six significant digits**, not machine precision: the
    measured worst case across the published grid is `|Δ logLik| = 2.343e-07` and
    `Σ_y` relative Frobenius `4.424e-05`.

    None of this generalises beyond the Gaussian closed-form path. Measured
    non-Gaussian speedups include zero-truncated Poisson ≈ 2.2× and Gamma ≈ 1.6×.

Poisson, NB2, Binomial, and Beta use analytic Laplace outer gradients by default
on plain no-mask/no-offset
fits, with finite-difference fallback; Gamma and the remaining finite-difference
Laplace paths continue to use finite differences. Sparse-Cholesky / CHOLMOD
calculations cannot generally use automatic differentiation directly. The
variational approximation (VA) estimator uses analytic inner and
envelope-theorem outer gradients; its timings depend on the model and should
not be inferred from the Gaussian benchmark.

## R bridge: match the model and parameter scales

R `gllvmTMB` can call GLLVModels.jl as its default Julia fitting path through the
R-side bridge. For results to agree, the bridge must reconcile a few
**convention differences** — the underlying models are the same, but the
parameter scales/structures differ. These are translation rules for the bridge,
not bugs on either side.

| Quantity | gllvm (R) | GLLVModels.jl | Bridge rule |
|----------|-----------|----------|-------------|
| NB2 dispersion | `φ` (dispersion), `Var = μ + μ²φ`; larger `φ` ⇒ more overdispersion | `r` (size), `Var = μ + μ²/r` | **`r = 1/φ`** (invert in both directions). Also propagates to ZINB / Hurdle-NB / grouped-NB |
| NB1 dispersion | `φ`, `Var = μ + μφ` | `φ`, `Var = μ(1+φ)` | identity (maps 1:1) |
| Gamma dispersion | `φ` = **shape**, `Var = μ²/φ` | `α` = **shape**, `Var = μ²/α` | relabel `α ↔ φ` (no inversion) |
| Beta precision | `φ`, `Var = μ(1-μ)/(1+φ)` | `φ` (same) | identity |
| Tweedie | power `ν`, `Var = φ·μ^ν`; the default `Power = 1.1` is **fixed**, not estimated (`Power = NULL` estimates it) | power `p`, `Var = φ·μ^p`, estimated; start `p_init = 1.5` | pass `Power = NULL` to `gllvm` to compare like with like. `p_init` only moves Julia's start and does not reproduce gllvm's fixed power (see the defaults table below) |
| Gaussian dispersion | per-species SD `φ_j` | single shared `σ` (profiled) | needs a per-species-variance Gaussian fit for exact parity |
| Dispersion **structure** | per-species by default (`disp.formula = NULL`) | NB2, Gamma and Tweedie: shared scalar by default in `fit_gllvm`, per-species via `disp_group = :species` or the grouped fitters (`gllvm(@formula(...))` is per-species for NB2 and Gamma); NB1, Beta and beta-binomial: per-species | route Julia through `fit_*_gllvm_grouped(Y; K, group = 1:p)`, **or** set gllvm `disp.formula = ~1` |
| Estimation method | default `method = "VA"` | default Laplace; VA available via `fit_*_gllvm_va` | pin matching methods; VA and LA differ in finite samples. The Julia VA posterior covariance is diagonal and gllvm's default is `Lambda.struc = "unstructured"`, so for `K ≥ 2` match it with `control.va = list(Lambda.struc = "diagonal")` |
| `confint` default method | `method = "profile"`, except `"wald"` for `parm = "Lambda…"`, ICC, communality and proportion, and Fisher-z for `rho` | `method = :wald` for every `parm` | pass `method` explicitly on both sides; a call with no `method` gives profile intervals in R and Wald intervals in Julia |
| `select_lv` default criterion | `criterion = "bic"`: penalty `log` of the number of observed cells (`p·n` with no missing values) | `criterion = :bic_sites`: penalty `log(n)`, `n` the number of sites | keep the default; pass `criterion = :bic` to reproduce R's choice. The two rules can pick different `K` on the same data |
| Binomial and Beta link | `link = "probit"` (for `method = "LA"` and the Beta family) | default `LogitLink()` | pass `link = ProbitLink()` to compare with a default `gllvm` fit; otherwise the two fit different models |
| Covariate scaling | `scale.X = TRUE` (covariates scaled when a fourth-corner model is fitted) | slopes are on the scale of the covariates you pass | standardise `X` yourself, or set `scale.X = FALSE` in `gllvm` |
| Fourth-corner traits | no argument; `fit$TR` is centred and scaled even with `scale.X = FALSE` | `fit_fourthcorner_gllvm` uses the traits as passed, so raw traits give a different model | standardise the traits first (then the two agree; see #1202) |
| Tweedie power | `Power = 1.1` is **fixed** unless `Power = NULL` (experimental) | the power is estimated | a default `gllvm` Tweedie fit has one parameter fewer; the "default start" in the Tweedie row above is a starting value only on the Julia side |
| Ordinal with Laplace | refused in `gllvm` 2.0.15 ("Laplace's method cannot yet handle ordinal data") | no Laplace reference for ordinal | compare against `gllvm` with VA only |

### Families, dispersion, and measured covariates

More models can be fitted directly in Julia than through the R bridge. The
current `gllvmTMB(..., engine = "julia")` bridge supports complete, balanced,
one-part reduced-rank models for Gaussian, Poisson, Binomial, NB2, NB1, Beta,
Gamma, and Ordinal-probit no-X fits. For NB2, NB1, Beta, and Gamma, the Julia
bridge default now routes through per-trait grouped-dispersion fitters
(`group = 1:p`) so the dispersion structure matches native
`gllvmTMB`/`gllvm`; grouped-dispersion Wald/profile/bootstrap intervals are
available through the same bridge for models without covariates. Ordinal and
ordinal-probit bridge models use per-trait cutpoints by default and return
`cutpoints` as a NaN-padded trait x threshold matrix plus per-trait
`n_categories`, `cutpoint_mode = "per_trait"`, and `cutpoint_link`; per-trait
ordinal CI endpoints remain unavailable. Fixed-effect
covariates (`X`) are supported for complete, balanced one-part Gaussian, Poisson,
Binomial, NB2, NB1, Beta, and Gamma fits (NB1 via per-trait
`fit_nb1_gllvm_grouped_cov`; the `nbinom1` comparison with covariates had
absolute log-likelihood difference ≈1.53e-9 at relative tolerance 1e-6, seed=48).
`GLLVModels.bridge_capabilities()` lists which Julia models the bridge
supports, with an explicit status for each. Models available only in Julia
are marked as unavailable from R.
For Gaussian covariate fits the bridge returns `mean_coef`, the full coefficient
vector for the supplied `X` array, so the R side can reconstruct in-sample
fitted values without guessing from the per-trait mean summary. When the R side
passes a fixed-zero coefficient mask through `options["coef_fixed"]`, the bridge
returns the full coefficient vector with constrained entries equal to zero plus
`mean_coef_status` (Gaussian) or `gamma_status` (non-Gaussian) so the R package
can print fixed rows without treating them as estimated parameters.

### Predictors of latent scores

Predictor-informed latent-score covariates (`X_lv`) are supported for
complete-response ordinary Gaussian, Poisson (log link), shared-dispersion NB2,
shared-shape Gamma, shared-precision Beta, binomial logit/probit/cloglog, and
native shared-cutpoint Ordinal logit point fits. The Gaussian bridge centres
responses by trait means and returns those means as `alpha`; the Poisson, NB2,
Gamma, Beta, and binomial bridges keep per-trait link-scale intercepts in
`alpha` (the NB2, Gamma, and Beta `X_lv` routes use the
shared-dispersion/shape/precision fitter, not the per-trait grouped route).
Native shared-cutpoint Ordinal `X_lv` is available only in Julia; the per-trait
ordinal R bridge does not support this extension. These models return total
latent scores
in `scores` and add `scores_mean`, `scores_innovation`, `alpha_lv`, and
rotation-stable `lv_effects = Lambda * alpha_lv'`. Native GLLVModels.jl can compute
uncertainty for the ordinary `B_lv` product, including profile intervals for
selected entries. The R bridge currently returns Wald intervals for its
documented `X_lv` routes. Response masks, simultaneous fixed-effect `X`,
mixed-family fits, grouped-dispersion `X_lv`, profile or bootstrap `X_lv`
intervals through R, per-trait ordinal `X_lv`, and two-part `X_lv` are not yet
available.

### Missing responses and predictions

Missing responses are supported only for one-part bridge fits without
covariates, through an explicit `mask` (`true = observed`). Complete
R-to-Julia calls have been tested for Poisson, Bernoulli Binomial, NB2, NB1,
Beta, Gamma, and Ordinal-probit. Gaussian response masks are also accepted on
the plain no-X route (#912; `bridge_capabilities()` reports
`missing_response = true` for Gaussian): the trait means are estimated together with
the loadings, as in gllvmTMB, and masked cells are excluded from the likelihood. A masked Gaussian
bridge fit still refuses confidence intervals (`ci_method` other than
`"none"`), `reml = true`, `X`, and `X_lv` with an `ArgumentError`.
From R, `gllvmTMB(..., engine = "julia")` refuses a Gaussian fit with masked
responses (gllvmTMB #1840 kept that refusal until alpha is estimated jointly,
which this package now does; the refusal itself is in gllvmTMB). The default `engine = "tmb"` does fit Gaussian data with
missing responses.

Ordinal-probit comparisons check fitting, observation counts, masks, and links.
Julia returns per-trait cutpoints and category counts, but the R implementation
must also support prediction from those values before an ordinal prediction
method can use them. NB1 post-fit prediction, residual, augmentation,
and conditional simulation are routed for complete-data no-X fits and for masked
fits where the fitted means are available; masked simulation and masked
CI/profile/bootstrap refits remain rejected with explicit CI-status messages.
Combining `X` with a mask, ordinal covariate fits, structured covariance terms,
and user-selectable Julia optimizer controls remain unsupported through the bridge.

`NaN` in the response is treated differently by the two packages. gllvmTMB
(0.7.1) reads `NaN` and `NA` alike as a missing response and drops those rows from
the fit with a message (a 4-trait, 40-site long table with 3 cells set to `NaN`:
`nobs` 157 of 160, and the same log-likelihood as with `NA`). GLLVModels.jl does not
treat `NaN` as missing: a `NaN` at an observed cell of `Y` is an `ArgumentError` that names
the fitter and the first offending cell. This holds for the Gaussian, Poisson,
NB2, Binomial, Gamma and Beta routes of `fit_gllvm`; the note does not claim it for every
fitter. Mark unobserved cells `missing` or pass `mask` with `false` there; both fit, and a
cell hidden by `mask` may hold `NaN`. So a response table moved from gllvmTMB that
carries `NaN` needs `NaN` replaced by `missing` before the Julia fit.

### Different response families in one model

The mixed-family R bridge supports point estimates for complete, balanced,
trait-aligned data without covariates or missing responses. Its components
can be Gaussian, Poisson, Binomial, NB2, Beta, or Gamma. The bridge stores
per-trait `families` and `link` labels in response-row order, checks the selected
R model and agreement of direct and wrapped log-likelihoods, and supports
the current in-sample post-fit methods. Confidence intervals are unavailable.
Mixed-family X, masks, cbind/weights, REML, ordinal/NB1/two-part components, and CI endpoints
remain unsupported.

Gaussian traits differ from gllvmTMB here. `fit_mixed_gllvm` estimates
one SD per Gaussian trait (as CRAN `gllvm` does), whereas gllvmTMB estimates a single
`sigma_eps` shared by all Gaussian traits in a mixed-family fit. With two or more
Gaussian traits Julia has (number of Gaussian traits minus 1) more parameters, so the
two packages' `logLik`, `df`, `aic` and `bic` are not expected to match. The Julia
`logLik` is at least as high at the optimum, but the sign of the `aic` difference is
not fixed: it is 2 times the extra parameters minus 2 times the `logLik` gain. The
likelihood function itself is the same (tying the Julia sigmas to one value
reproduces gllvmTMB's `logLik`). Mixes with no Gaussian trait are unaffected.

REML is currently available only for Gaussian models. Non-Gaussian models use
the documented Laplace likelihood approximation; they should not be described
as REML fits.

### Further differences from R

Check these restrictions when translating an R analysis:

- **`ZNIB`** (zero-and-N-inflated binomial) — unsupported. The reference R
  implementation appears to evaluate the beta-binomial likelihood instead;
  the intended likelihood needs confirmation from its developers before a
  Julia counterpart can be compared with it.
- **corAR1 / corExp / corCS structured row effects, and `lvCor` correlated latent
  variables** — these are `gllvm` features, **not in gllvmTMB**, so they are out of
  scope for this bridge. (GLLVModels.jl does carry more general SPDE/Matérn-spatial and
  phylogenetic implementations, which gllvm/gllvmTMB lack.) gllvmTMB's own
  temporal source (`temporal_indep`, `temporal_dep`, `temporal_latent`, AR1 or
  OU on long data) is a different model; the temporal source alone and beside
  ordinary `unit` / `unit_obs` terms has a Julia counterpart, described on the
  [temporal page](temporal.md), and is not reached through this bridge.
- **Poisson observation weights with latent factors** — on the Poisson Laplace
  route, `weights` multiply each cell's conditional log-density (as in gllvmTMB).
  With `K = 0`, integer weights act like stacked replicates on the marginal
  objective; with `K ≥ 1` they are not frequency weights — scaling every weight
  by a constant does not scale `loglik` by that constant. `loglikelihood`, `aic` and
  `bic` refuse such a fit, except when every weight is exactly 0 or 1: the values are
  then those of the weight-1 cells, and `bic(fit, Y)` counts those cells only, while
  `nobs` counts every observed cell.
- **Per-trait nuisance-parameter intervals** — grouped NB2/NB1/Beta/Gamma/Tweedie
  CIs are supported on the native route (for grouped Tweedie, Wald and profile hold
  the power at its fitted value, and the bootstrap estimates it again if the fit
  did); per-trait ordinal Wald/bootstrap CIs are supported via `confint`
  on `OrdinalPerTraitFit` and `OrdinalPerTraitCovFit`. Through the R bridge, the
  grouped Tweedie and ordinal-cutpoint CI endpoints are not available.
- **`σ_phy` from `fit_gaussian_gllvm` is not gllvmTMB's `phylo_unique` scale
  (#136).** In the Julia row model, `σ_phy` is a signed parameter that enters
  the likelihood only as the last column of the augmented phylogenetic
  loading `Λ_phy_aug = hcat(Λ_phy, σ_phy)`, through
  `B = (Λ_phy_aug * Λ_phy_aug') .* Σ_phy` (the EM fitters `em_fit_phylo` and
  `em_fit_phylo_squarem` are the case with no `Λ_phy` columns). With
  `K_phy = 0`, signs are identified only within each group of rows that
  `Σ_phy` links by nonzero entries: inside a group the relative signs set the
  sign of each cross-trait entry of `B`, but each group's sign can flip on its
  own. For a tree-derived `Σ_phy` the root's daughter clades are always
  separate groups, because `sigma_phy_dense` drops the root edge, so the
  global sign anchor pins only the clade with the largest `abs(σ_phy)`; the
  global flip is the only symmetry only for a supplied `Σ_phy` that links all
  rows. With `K_phy ≥ 1`, `σ_phy` is not identified
  separately from `Λ_phy`; read the implied `B`, not per-entry intervals.
  With `X_lv`, the fitter skips both its sign-pattern search and its sign
  anchor. gllvmTMB's `phylo_unique` term (now spelled `phylo_indep()` on its
  own, or `phylo_latent(..., unique = TRUE)` when paired with a latent term)
  is a different model term: an independent phylogenetic field for each trait
  with its own scale (`exp(log_sd_phy_diag[t])` in the `phylo_diag` block of
  gllvmTMB's `src/gllvmTMB.cpp`, for the paired form). The two are not one
  parameter on two links: compare fitted models (log-likelihood, implied
  covariance), and do not expect the parameters to agree, even in absolute
  value. The Julia counterparts are `fit_kernel_indep_gllvm` for a standalone
  `phylo_indep()` and `fit_phylo_latent_gllvm(...; unique = true)` for the
  paired form (the latter a documented extra, not yet a verified twin).
- **Species-split cross-validation (`cv_gllvm(...; split = :species)`) is a
  known gap, not a checked match.** For the non-Normal families each fold
  fits the training species only, and the held-out species are scored with
  the training species' mean intercept. Held-out scores can therefore differ
  from what gllvmTMB gives for a comparable split. In the gllvmTMB source read
  for this page (read, not run), cross-validation is built cell by cell
  (`.cv_make_folds` in `R/cv-internal.R` holds out individual observed cells
  and refits with them masked); we found no species-level split there, so
  there is no like-for-like R reference for `:species`. Compare cross-validation
  scores with R only when both sides use the same train/test split, which in
  practice means the cell-wise `:random` split with the same held-out cells.

## Reproducing a CRAN `gllvm` fit

For model structures that the R package `gllvm` (CRAN) fits and `gllvmTMB` does not, `gllvm` with `method = "LA"` is the R reference: reduced-rank terms (`num.RR`), concurrent ordination (`num.lv.c`), fixed and random row effects, species-specific slopes (`formula = ~ x1 + x2` with `X`), the fourth-corner model, and offsets. The map and defaults below were checked against `gllvm` 2.0.15 (R 4.6.1, `method = "LA"`, `n.init = 1`). Compare log-likelihoods first. Loadings and latent scores are identified only up to rotation and sign, so compare `ΛΛᵀ`.

| Quantity | `gllvm` 2.0.15 | GLLVModels.jl | Note |
|---|---|---|---|
| species intercepts | `params$beta0` | `fit.β` | equal |
| loadings | `params$theta %*% diag(params$sigma.lv)` | `fit.Λ` | compare `ΛΛᵀ` |
| fixed row effects | `row.eff = "fixed"`, `params$row.params` (length `n - 1`) | `fit_roweffect_gllvm`, `ρ[2:n]` | site 1 is the reference (0) on both sides |
| random row effect | `row.eff = "random"`, `params$sigma` | `fit_row_random_gllvm`, `σ_row` | standard deviation on both sides |
| species-specific slopes | `X` with `formula = ~ x1 + x2`, `params$Xcoef` (`p × q`) | `fit_gllvm_speciescov`, `fit.B` (`p × q`) | |
| shared covariate slope | `row.eff = ~ x1` with `studyDesign`, `params$row.params.fixed` | `fit_gllvm_cov`, `fit.γ` | `X` with `formula` in `gllvm` gives species-specific slopes, not a shared one |
| fourth-corner | `TR`, `formula = ~ x1:z1 + ...`, `params$B` ordered `x1:z1, x2:z1, x1:z2, x2:z2` | `fit_fourthcorner_gllvm`, `fit.C[k, l]` (`k` covariate, `l` trait) | reorder before comparing |
| offset | `n × p` matrix | `p × n` matrix | transpose |
| reduced rank | `num.RR`, `params$LvXcoef` (`q × K`) with `theta` | `fit_rrr_gllvm`, `B` (`q × K`) with `Λ` | compare the products `theta %*% t(LvXcoef)` and `Λ B'`. In the one cell run here (Poisson, `K = 1`) `gllvm`'s single start stopped 2.16 log-likelihood units below Julia's, so the products differ, and Julia's `dof` is 23 against `gllvm`'s 22 (the parameter count is an open question, #1199) |
| concurrent ordination | `num.lv.c`, `LvXcoef` with `theta` | `fit_constrained_gllvm`, `B` with `Λ` | compare the same products; in the one cell run here the log-likelihoods agree to 3e-6, the products to 1e-4, and the parameter counts (23) are equal |

Defaults of `gllvm` 2.0.15 that change the model (set them explicitly before comparing):

| `gllvm` default | Effect | In GLLVModels.jl |
|---|---|---|
| `link = "probit"` for binomial and beta with `method = "LA"` | a default binomial fit is a probit model | binomial default is `LogitLink()`; pass `link = ProbitLink()` to match |
| `scale.X = TRUE` (the help page says covariates are scaled when a fourth-corner model is fitted) | fourth-corner coefficients are on the standardised scale | covariates are used as given; pass `scale.X = FALSE` to `gllvm` |
| fourth-corner traits `TR` are centred and scaled, also with `scale.X = FALSE` | with no covariate main effects, centring adds a per-site term, so `gllvm` fits a different model from Julia on raw traits | standardise the traits yourself before `fit_fourthcorner_gllvm` |
| `Power = 1.1` in the Tweedie family: the power is fixed; `Power = NULL` estimates it | in a default `gllvm` Tweedie fit the power is not a free parameter | Julia estimates the power; pass `Power = NULL` to `gllvm` |
| `disp.formula = NULL`: one dispersion per species | see the dispersion rows of the table above | shared by default; use the grouped fitters |
| `control.va = list(Lambda.struc = "unstructured")` for `method = "VA"` | see the variational note in the estimation-method row above | diagonal posterior |
| ordinal with `method = "LA"` is refused | there is no Laplace reference for ordinal responses | compare with `gllvm` VA or EVA only as an approximation |

The fourth-corner default is the one that is easy to miss. In a Poisson example (8 species, 60 sites, two covariates, two traits, `K = 1`) `gllvm` gives a log-likelihood of -1045.151403 for raw traits and for standardised traits alike, while `fit_fourthcorner_gllvm` gives -812.378075 on the raw traits and -1045.151403 on the standardised ones.

Checked by running, on a Poisson example (6 species, 40 sites, `K = 1`) with one cell per structure (none, fixed row effect, random row effect, species slopes, fixed row effect plus species slopes, fourth-corner, offset): the log-likelihoods agree to 3e-8 or better and the parameter counts are equal. The shared-slope row (`fit_gllvm_cov` against `row.eff = ~ x1`) was checked on one further cell: log-likelihoods -463.9574057172 and -463.9574057 with `dof` 13 against `df` 13, slopes 0.235496 and 0.235495. The maps for species slopes, fixed row effects and the fourth-corner coefficients (after reordering) agree to 1e-4 or better, and the random row-effect standard deviations to about 1e-6 (relative). Not checked here for any family other than Poisson, and `num.RR` and `num.lv.c` on one cell each only.

## Why likelihood approximations can differ

### Laplace curvature: Fisher vs observed

`gllvmTMB` is built on TMB, whose `MakeADFun(..., random = ...)` differentiates
the coded joint negative log-likelihood. Its Laplace log-determinant therefore
uses the **observed** joint Hessian: the curvature of that likelihood at the
fitted values. GLLVModels.jl implements its Laplace calculations directly, and
several of them used the **Fisher (expected)** information in that role instead.

The two coincide at canonical links — Poisson/log and Binomial/logit, where the
curvature is free of `y`. For other families and links, the two can differ.

The documented choices and comparisons are:

- **Using observed curvature:** NB1, NB2, Beta with the logit link, Student-t,
  `truncated_nbinom2`, `Exponential`, `DeltaGamma`, ZIP, ZINB, **`Gamma`** through
  `fit_gllvm(Y; family = Gamma())` — and, as of 2026-08-28, the
  shared **Tweedie** route (`fit_tweedie_gllvm`) and **`Binomial`/probit**.
  TMB obtains observed curvature by differentiating the joint negative
  log-likelihood for each family.
- **Still using the Fisher weight.** The log-likelihood of these fits, and so their AIC,
  BIC and likelihood-ratio values, will not match TMB's to machine precision:
  - **GP-1**, by decision: a minority of tested examples fail badly under observed
    curvature.
  - **Beta with the probit or cloglog link** ([`fit_beta_gllvm`](@ref) with `link`). Only
    the logit link has an observed weight there. In 8 simulated probit data sets the
    Fisher value was 0.7 to 3.6 log-likelihood units above the one R `gllvm` reports at
    the same estimates ([#1229](https://github.com/itchyshin/GLLVModels.jl/issues/1229)).
    `gllvmTMB` itself has only the logit link for Beta.
  - **Other one-part family and link pairs without an observed default of their own**, for
    example Gamma or NB2 with a link other than log.
  - **Three two-part families:** Hurdle-NB, Beta-hurdle and ZIB. Their fitters accept
    `hessian = :observed`, but it gives the same value as `:fisher`.
- `Binomial` at the **cloglog** link and the grouped **Tweedie** route both
  default to `:observed`. For cloglog, numerical quadrature agrees with R to
  7.4e-12; the prior `:fisher` default was a Julia-side error. Grouped
  Tweedie reduces exactly to the shared route under the same default when
  `G = 1`.
- **Not a uniform improvement.** Against numerical quadrature, the observed
  curvature is decisively closer for Gamma (12/12 seeds, 20–60× smaller error)
  and for NB2 (87% of 150 examples in the curvature comparison, 2026-08-27),
  but *not* for Beta, and measurably worse for GP-1's dispersion recovery. So
  evidence for one family does not establish better accuracy for another.

Where a curvature has been corrected, the previous behaviour stays reachable
through `hessian = :fisher` on the corresponding marginal.

## Choosing your next step

For a native Julia analysis, choose the response family and structure in the
tables above, then read the corresponding [response-family guide](response-families.md)
or [structured-dependence guide](structured-dependence.md). For an analysis
called from R, also check the bridge restrictions above: a native Julia
fitter does not automatically become available through `engine = "julia"`.

The principal remaining extensions are:

- **Structured dependence with non-Gaussian responses** — phylogenetic and
  spatial latent-field models are available, but a general dense species
  covariance `u ~ N(0, σ²Σ)` shared across sites and a scalable determinant for
  very many responses are still missing.
- **Formula interface** — `gllvm(@formula(y ~ 1 + covariates), Y, data; family, K)`
  accepts continuous fixed effects, with the wide and long interfaces listed
  above. Custom `traits()`/`phylo()`/`latent()` terms, categorical covariates,
  and random slopes `(1 + x | g)` are not yet available.
- **R bridge (`engine = "julia"`)** — the bridge supports documented
  models and summaries described above. Remaining extensions include
  covariates together with missing responses, mixed-family covariates and
  intervals, masked confidence intervals, structured dependence, and broader
  post-fit methods. Use the family-specific descriptions above to distinguish
  available intervals from those still unsupported.
