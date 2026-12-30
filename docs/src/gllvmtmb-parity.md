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
`repeatability`), as gllvmTMB withdraws all four at its P1 reference. The former `icc` profile estimated only a
diagonal-companion ratio, while the other three await an exact constraint solver. The
Julia refusal matches R's outcome, not its mechanism. `:wald` and `:bootstrap`
remain available for all four.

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
the full R wide-table formula grammar, all mixed-family combinations, or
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
| Hurdle (Poisson / NB2) | ✅ | For the replicated rank model, use `hurdle_poisson()` or `hurdle_nbinom2()` in both packages. Occurrence has one logit intercept per response, and the positive count model uses two covariance sources. Julia also has matrix fits with `HurdlePoisson()` and `HurdleNB()`. |
| Zero-inflated (ZIP / ZINB / ZIB) | ✅ | structural zero × Poisson / NB2 / Binomial; zero-inflation intercept-only (Λ_z = 0) so the coupled-zero cross-term drops out |
| Ordered-beta | ✅ | proportions / cover with point masses at 0 and 1; `fit_gllvm(Y; family = OrderedBeta())`; the marker's `c0`, `c1`, and `φ` values do not fix the fitted parameters. Available in Julia; no matching family in the reference R package |
| Beta-hurdle | ✅ | For the replicated rank model, use `delta_beta()` in R and `BetaHurdle()` in Julia. Both use a logit occurrence intercept and a logit mean for positive proportions. Julia also has a matrix fit with `BetaHurdle()`. |
| Exponential | ✅ | positive continuous, `Var = μ²` (Gamma with shape α=1) |
| Tweedie | ✅ | compound Poisson–Gamma (1<p<2); `fit_tweedie_gllvm`, Dunn–Smyth density series |
| Conway–Maxwell–Poisson | ✅ ⚡ | under- or over-dispersed counts; `fit_gllvm(Y; family = COMPoisson())`; `ν` is always estimated rather than fixed by the marker's value. Available in Julia; no matching family in the reference R package |

## Model structure

| Capability | GLLVModels.jl | Notes |
|-----------|:---:|-------|
| Latent-variable ordination (loadings) | ✅ | any `K`; canonical SVD rotation |
| Fixed-effect covariates (`Xβ`) | ✅ Gaussian · ✅ non-Gaussian (GLM families) | Shared site-X: Poisson/Binomial via `fit_gllvm_cov`; NB2/NB1/Beta/Gamma public/bridge default via `fit_*_gllvm_grouped_cov` (per-trait φ/α + shared `γ`; NB1 = `fit_nb1_gllvm_grouped_cov`); Ordinal via `fit_ordinal_gllvm_pertrait_cov` (per-trait cutpoints τ₁=0 / K−2 + shared `γ`; checked against R's `ordinal_probit`). Shared-dispersion + X remains `fit_gllvm_cov` where that path exists (incl. shared-φ NB1 opt-in). Gaussian `β_fixed` / non-Gaussian `γ_fixed` zero masks supported. |
| Between / within (multilevel) | ✅ Gaussian | [Ordinary wide and long formulas](#paired-replicated-gaussian) use `unit` and `unit_obs` for the two grouping levels. `K_W` and `has_diag` in `fit_gaussian_gllvm` do not give this split: with one column of `Y` per unit, only the sum of the two tiers is identified (see [Model](model.md), Identifiability) |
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
| `predict` / `fitted` | ✅ | all families (ordinal adds `:prob` / `:class`) |
| `residuals` (Dunn–Smyth + Pearson) | ✅ | all families |
| `simulate` (parametric draw from a fit) | ✅ selected non-Gaussian | `simulate(fit, n)` for scalar-mean GLM-style fits and Tweedie; `simulate(fit, X)` for covariate fits. Two-part bootstrap CIs use internal samplers, but public `simulate` methods are not universal. |
| `aic` / `bic` / `show` | ✅ | all families |
| Σ_y / communality / correlation / phylo signal H² | ✅ Gaussian | report-ready extractors |
| Confidence intervals (Wald / profile / bootstrap) | ✅ scalar/grouped dispersion · 🔨 per-trait ordinal | Gaussian, scalar-dispersion GLM families, grouped-dispersion NB2/NB1/Beta/Gamma, the two-part families, and shared-cutpoint ordinal via `confint(fit, Y; method=…)`; per-trait ordinal-cutpoint CI endpoints are follow-ups; bootstrap is thread-parallel |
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
| `@formula` fixed effects | ✅ matrix + long data | `gllvm(@formula(y ~ 1 + x), Y, data; …)` or `gllvm(@formula(y ~ 1 + x), long; response, unit, …)` |
| Wide Gaussian `responses(...)` and `latent(...)` | ✅ one row per unit | `gllvm` accepts a quoted Julia expression and a table |
| Wide Poisson `responses(...)` and `latent(...)` | ✅ complete counts, one row per unit | Use `family = Poisson()` and `unique = false` |
| Wide binomial `responses(...)` and `latent(...)` | ✅ 0/1 columns and trial pairs | Use `family = Binomial()` and `unique = false` |
| Structured terms | Defined by the formula route | See [Structured-term fitting](structured-term-fitting.md) for admitted terms and data layouts |

### [Screen binary responses before fitting](@id formula-screen)

Both screens use two binary responses and duplicate predictors. The wide
formula applies the predictors separately to each response. The long
formula expresses the same design using response interactions. R's
screen selects the label column with `trait = "response"`.
Julia uses `response = :response`.

```r
library(gllvmTMB)

x <- rep(c(0L, 1L), 6)
wide <- data.frame(unit = seq_along(x), a = x, b = 1L - x, x, x_dup = x)
long <- rbind(
  data.frame(unit = wide$unit, response = "a", value = wide$a, x, x_dup = x),
  data.frame(unit = wide$unit, response = "b", value = wide$b, x, x_dup = x)
)
wide_screen <- screen_gllvmTMB(
  responses(a, b) ~ 1 + x + x_dup + latent(1 | unit, d = 2, unique = FALSE),
  wide, family = binomial(), unit = "unit"
)
long_screen <- screen_gllvmTMB(
  value ~ 0 + response + response:x + response:x_dup +
    latent(0 + response | unit, d = 2, unique = FALSE),
  long, family = binomial(), unit = "unit", trait = "response"
)
print(wide_screen)
screen_table(wide_screen, "design")
screen_table(long_screen, "design")
```

```julia
using GLLVModels
using Distributions: Binomial

x = repeat([0, 1], 6)
unit = collect(eachindex(x))
wide = (; unit, a = x, b = 1 .- x, x, x_dup = x)
long = (unit = repeat(unit, 2), response = repeat(["a", "b"]; inner = length(x)),
        value = vcat(wide.a, wide.b), x = repeat(x, 2), x_dup = repeat(x, 2))
wide_screen = screen_gllvmTMB(
    :(responses(a, b) ~ 1 + x + x_dup + latent(1 | unit, d = 2, unique = false)),
    wide; family = Binomial(), unit = :unit,
)
long_screen = screen_gllvmTMB(
    :(value ~ 0 + response + (response & x) + (response & x_dup) +
      latent(0 + response | unit, d = 2, unique = false)),
    long; family = Binomial(), unit = :unit, response = :response,
)
display(wide_screen)
screen_table(wide_screen, "design")
screen_table(long_screen, "design")
```

The fixed-effect design has rank four with six columns. The screen flags
the deficiency before you fit. The summary and recommendation tables also
show where the binary responses complement each other. The text display
counts all actionable rows and shows the first five. Read
`screen_table(wide_screen, "recommendations")` for the complete table.

### [Read a Gaussian latent-rank report](@id diagnostic-rank-display)

Use the [measurements with four responses](assets/gaussian-unit-effect-sd.csv)
to compare one and two axes. Both examples use BIC with the number of
units in the penalty. The table prints cell-based BIC and unit-based
`BIC_sites` side by side. The star marks the selected rank.

```r
library(gllvmTMB)
wide <- read.csv("gaussian-unit-effect-sd.csv")
selection <- select_lv(
  responses(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = FALSE),
  wide, unit = "id", d_max = 2, criterion = "bic_sites"
)
print(selection)
```

```julia
using GLLVModels, DelimitedFiles
values, header = readdlm("gaussian-unit-effect-sd.csv", ',', Any; header = true)
wide = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(values))))
selection = select_lv(
    :(responses(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = false)),
    wide; unit = :id, d_max = 2, criterion = :bic_sites, pd_hessian = true,
)
show(stdout, MIME"text/plain"(), selection; rule = :gllvmtmb)
```

To run the same comparison from long data, keep one value per unit
and response. Here the four columns become one measured column.

```r
long <- data.frame(
  unit = rep(wide$id, 4),
  response = rep(c("a", "b", "c", "d"), each = nrow(wide)),
  value = c(wide$a, wide$b, wide$c, wide$d)
)
selection_long <- select_lv(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
  long, response = "response", unit = "unit", d_max = 2, criterion = "bic_sites"
)
print(selection_long)
```

```julia
long = (
    unit = repeat(wide.id, 4),
    response = repeat(["a", "b", "c", "d"]; inner = length(wide.id)),
    value = vcat(wide.a, wide.b, wide.c, wide.d),
)
selection_long = select_lv(
    @formula(value ~ 1), long; response = :response, unit = :unit,
    d_max = 2, criterion = :bic_sites, pd_hessian = true,
)
show(stdout, MIME"text/plain"(), selection_long; rule = :gllvmtmb)
```

The Julia long formula fits one intercept per response. This selector
requires a complete, finite grid. The two input layouts give the same
candidate scores and selected rank on this table.

The explicit Julia report flags an accepted rank as saturated when its
likelihood ties the best smaller rank within the R tolerance. A failed
fit keeps its row and message. Use `display(selection)` for the native
Julia view, or read `selection.best` for the selected Julia fit.
A missing `pdHess` field means available curvature was not determined.

### Fit the same wide Gaussian model in R and Julia

Download the [Gaussian example data](assets/gaussian-model-comparison.csv).
The table has one row per sampling unit and three measured response
columns, `a`, `b` and `c`. Both formulas fit a separate intercept per
response, one latent axis and a shared observation residual SD.

```r
library(gllvmTMB)

data <- read.csv("gaussian-model-comparison.csv")
wide <- transform(data, unit = id)
fit <- gllvmTMB(
  responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  data = wide, unit = "unit"
)
profile_wide <- confint(fit, parm = "b_fix[1]")
```

```julia
using DelimitedFiles, GLLVModels

rows = readdlm("gaussian-model-comparison.csv", ',', Float64; skipstart = 1)
data = (; id = Int.(rows[:, 1]), a = rows[:, 2], b = rows[:, 3], c = rows[:, 4])
wide = (; unit = data.id, a = data.a, b = data.b, c = data.c)
fit = gllvm(
    :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    wide; unit = :unit,
)
profile_wide = confint(fit; parm = "b_fix[1]", method = :profile, format = :matrix)
```

To use one row per measurement, continue with [the same model from long
data](@ref "Fit the same model from long data").

R defaults to a profile interval for this fixed effect. Julia defaults
to Wald. The explicit Julia options select the profile method and
a two-column result with row and column names. For Julia's default
interval use `confint(fit; parm = "beta[1]")`.

### Fit the same model from long data

Use [the wide fit and table](@ref "Fit the same wide Gaussian model in R and Julia")
to make one row per unit and response.
`unit` identifies the sampling unit, `response` names the response,
and `value` stores the measurement.

```r
stacked <- stack(wide[c("a", "b", "c")])
long_data <- data.frame(
  unit = rep(wide$unit, times = 3L),
  response = stacked$ind,
  value = stacked$values
)
fit_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
  data = long_data, response = "response", unit = "unit"
)
profile_long <- confint(fit_long, parm = "b_fix[1]")
```

```julia
long_data = (
    unit = repeat(wide.unit, 3),
    response = repeat(["a", "b", "c"]; inner = length(wide.unit)),
    value = vcat(wide.a, wide.b, wide.c),
)
fit_long = gllvm(@formula(value ~ 1), long_data;
                 K = 1, response = :response, unit = :unit, keep_data = true)
Y = permutedims(hcat(wide.a, wide.b, wide.c))
profile_long = confint(fit_long; y = Y, parm = "beta[1]", method = :profile)
```

Julia adds a separate intercept for each response. In R, `0 + response`
supplies those intercepts explicitly. For the Julia long fit, pass the
measurements as a response-by-unit matrix for the profile refit. The long
result provides `lower` and `upper` vectors. The profile bounds agree
across the two layouts on this table.

### [Simulate an ordinary Gaussian fit](@id ordinary-gaussian-seeded-simulation)

Reuse the wide `fit` and long `fit_long` above. Condition on the
fitted modes to draw observation errors around each fitted mean.

```r
wide_draws <- simulate(fit, nsim = 5, seed = 173, condition_on_RE = TRUE)
long_draws <- simulate(fit_long, nsim = 5, seed = 173, condition_on_RE = TRUE)
wide_rank <- residuals(fit, type = "simulation_rank", nsim = 5, seed = 173, trait = "a")
long_rank <- residuals(fit_long, type = "simulation_rank", nsim = 5, seed = 173, trait = "a")
diagnostic_table(wide_rank)
diagnostic_table(long_rank)
```

```julia
wide_draws = simulate(fit; rule = :gllvmtmb, nsim = 5, seed = 173, condition_on_RE = true)
long_draws = simulate(fit_long; rule = :gllvmtmb, nsim = 5, seed = 173, condition_on_RE = true)
wide_rank = residuals(fit; type = :simulation_rank, nsim = 5, seed = 173, response = "a")
long_rank = residuals(fit_long; type = :simulation_rank, nsim = 5, seed = 173, response = "a")
diagnostic_table(wide_rank)
diagnostic_table(long_rank)
```

Each matrix has one column per draw in the fitted row order. The same
seed assigns draws to different unit-response keys if the two layouts
order their rows differently. With `response = "include"`,
unmeasured cells consume observation draws and then return missing
values. Rank residuals use a separate seed and omit unmeasured outcomes
from the ranks.

Set `condition_on_RE` to false for new latent modes. In a seeded
comparison against an R fit, give Julia the R factor order as
`level_order` and align the signs of the fitted axes with
`loading_signs` when needed. These settings affect the seeded mapping
and preserve the model covariance.

For draws on fresh rows, pass the same table you would use with
`predict`. The repeated key below gets a separate observation draw.
The unseen unit uses its population prediction. The R wide fit uses
its fitted synthetic `trait` column for this prediction table.

```r
grid <- data.frame(unit = c(7L, 999L, 7L), response = c("b", "a", "b"))
wide_grid <- setNames(grid, c("unit", "trait"))
wide_fresh <- simulate(fit, newdata = wide_grid, nsim = 5, seed = 173)
long_fresh <- simulate(fit_long, newdata = grid, nsim = 5, seed = 173)
```

```julia
grid = (; unit = [7, 999, 7], response = ["b", "a", "b"])
wide_fresh = simulate(fit; rule = :gllvmtmb, newdata = grid, nsim = 5, seed = 173)
long_fresh = simulate(fit_long; rule = :gllvmtmb, newdata = grid, nsim = 5, seed = 173)
```

### [Replace the deprecated R wide helper](@id replace-r-wide-helper)

For a complete Gaussian matrix with units in rows and responses in
columns, convert the matrix to a wide table and fit through ordinary
`gllvm`. The checked R helper call used `gllvmTMB_wide(Y, d = 1)`.
Its replacement uses one latent axis and a separate diagonal variance
per response, specified with `unique = true`.

```julia
using GLLVModels

# Y has four response columns in order a, b, c, d.
data = (unit = 1:size(Y, 1), a = Y[:, 1], b = Y[:, 2],
        c = Y[:, 3], d = Y[:, 4])
fit = gllvm(
    :(responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = true)),
    data; unit = :unit,
)
coef(fit)
nobs(fit)
extract_Sigma(fit; level = :unit, part = :total).Sigma
```

The intercepts follow the column order in `responses(...)`. Both
packages fix a small observation residual under this one-row-per-unit
design. The unit covariance report gives the fitted loading covariance
and response-specific diagonal variances.

### [Report unit-by-response random-effect SDs](@id unit-effect-sd)

Download the [Gaussian response table](assets/gaussian-unit-effect-sd.csv).
Each unit has one row containing four responses. The formula estimates one
latent axis and an independent variance for each response. The independent
effects form the `diag_unit` block.

```r
library(gllvmTMB)

data <- read.csv("gaussian-unit-effect-sd.csv")
fit <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = TRUE),
  data = data, unit = "id"
)
effect_sd <- getREsd(fit, block = "diag_unit")
labels <- c("a", "b", "c", "d")
long <- do.call(rbind, lapply(labels, function(label) {
  data.frame(unit = data$id, response = label, value = data[[label]])
}))
long_fit <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = TRUE),
  long, unit = "unit", response = "response"
)
long_sd <- getREsd(long_fit, block = "diag_unit")
stopifnot(identical(dim(effect_sd), c(4L, nrow(data))))
```

```julia
using DelimitedFiles, GLLVModels, Statistics

values, _ = readdlm("gaussian-unit-effect-sd.csv", ',', Float64; header = true)
data = (id = Int.(values[:, 1]), a = values[:, 2], b = values[:, 3],
        c = values[:, 4], d = values[:, 5])
fit = gllvm(
    :(responses(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = true)),
    data; unit = :id,
)
effect_sd = getREsd(fit; block = "diag_unit")
labels = ["a", "b", "c", "d"]
long = (unit = repeat(data.id, 4),
        response = repeat(labels; inner = length(data.id)),
        value = vcat(data.a, data.b, data.c, data.d))
fixed_residual_sd = max(1e-3 * std(long.value), 1e-6)
long_fit = gllvm(
    @formula(value ~ 1), long; unit = :unit, response = :response, K = 1,
    pervar = true, fixed_residual_sd, keep_data = true,
)
long_sd = getREsd(long_fit; block = "diag_unit")
@assert size(effect_sd) == (4, length(data.id))
@assert long_sd ≈ effect_sd
```

Rows and columns follow the fitted response and unit levels. The wide
formula takes response order from `responses(...)`. The long Julia
formula sorts both sets of labels. `pervar = true` adds the independent
unit variance for each response. The example fixes the small observation
SD to R's convention and uses `keep_data = true` to retain the fitted
design. Each reported SD includes uncertainty in the fitted parameters
and latent scores, plus the variability of the independent effect.

#### Profile a response's total unit variance

Use either fit above to profile the sum of the response's shared loading
variance and its fitted unique unit variance. The separate observation
residual does not enter this variance. The fits in this example contain
only a unit-tier diagonal.

```r
profile_ci_total_variance(fit, tier = "unit", trait_idx = c(3L, 1L), level = 0.90)
profile_ci_total_variance(long_fit, tier = "unit", trait_idx = c(3L, 1L), level = 0.90)
```

```julia
profile_ci_total_variance(fit; tier = :unit, trait_idx = [3, 1], level = 0.90)
profile_ci_total_variance(long_fit; tier = :unit, trait_idx = [3, 1], level = 0.90)
```

Omit `trait_idx` to report all responses in fit order. Repeating an index
repeats its row. Computed endpoints carry the `route-only` interval
status used by R for this penalty-profile approximation.

#### [Read between- and within-unit covariance](@id paired-sigma-bw)

Use the two fits from the previous example. Read the between-unit
component with `extract_Sigma` and `level = "unit"`. These fits have
one measurement per response and unit, so there is no separate
within-unit covariance tier.

```r
between_wide <- extract_Sigma(fit, level = "unit", link_residual = "none")
between_long <- extract_Sigma(long_fit, level = "unit", link_residual = "none")
within <- extract_Sigma(fit, level = "unit_obs", link_residual = "none")
```

```julia
between_wide = extract_Sigma(fit; level = :unit, link_residual = :none)
between_long = extract_Sigma(long_fit; level = :unit, link_residual = :none)
within = extract_Sigma(fit; level = :unit_obs, link_residual = :none)
```

The two between-unit reports contain the fitted covariance `Sigma`
and correlation `R`. The within-unit call returns `NULL` in R and
`nothing` in Julia. Existing `extract_Sigma_B` and `extract_Sigma_W`
calls keep their historical field names. For grouped Beta fits, use
`link_residual = :none` in Julia to request the latent covariance used
by the R legacy call. For a native single-tier `GllvmFit`, use
`rule = :gllvmtmb` to request the same absent-tier result; its default
within-unit report includes observation variance.

### [Fit between- and within-unit Gaussian covariance](@id paired-replicated-gaussian)

Use the [replicated Gaussian data](assets/replicated-gaussian.csv).
The wide data have one row per observation record. The long data
have one measurement per response and record. Each record belongs
to one unit. Use `unit` for the between-unit covariance and
`unit_obs` for the within-unit covariance.

```r
library(gllvmTMB)
wide <- read.csv("replicated-gaussian.csv")
labels <- c("a", "b", "c")
long <- do.call(rbind, lapply(labels, function(label) {
  data.frame(unit = wide$unit, unit_obs = wide$unit_obs,
             response = label, value = wide[[label]])
}))
observation_sd <- 0.001 * sd(long$value)
wide_fit <- gllvmTMB(
  responses(a, b, c) ~ 1 +
    latent(1 | unit, d = 1, unique = TRUE) +
    latent(1 | unit_obs, d = 1, unique = TRUE),
  wide, unit = "unit", unit_obs = "unit_obs", known_sigma_eps = observation_sd
)
long_fit <- gllvmTMB(
  value ~ 0 + response +
    latent(0 + response | unit, d = 1, unique = TRUE) +
    latent(0 + response | unit_obs, d = 1, unique = TRUE),
  long, unit = "unit", unit_obs = "unit_obs", response = "response",
  known_sigma_eps = observation_sd
)
between <- extract_Sigma(wide_fit, level = "unit")
within <- extract_Sigma(long_fit, level = "unit_obs")
training <- predict(long_fit)
```

```julia
using DelimitedFiles, GLLVModels, Statistics
raw, _ = readdlm("replicated-gaussian.csv", ',', Any; header = true)
wide = (unit = String.(raw[:, 1]), unit_obs = String.(raw[:, 2]),
        a = Float64.(raw[:, 3]), b = Float64.(raw[:, 4]), c = Float64.(raw[:, 5]))
labels = ["a", "b", "c"]
long = (unit = repeat(wide.unit, 3), unit_obs = repeat(wide.unit_obs, 3),
        response = repeat(labels; inner = length(wide.unit)),
        value = vcat(wide.a, wide.b, wide.c))
observation_sd = 0.001 * std(long.value)
wide_fit = gllvm(
    :(responses(a, b, c) ~ 1 +
      latent(1 | unit, d = 1, unique = true) +
      latent(1 | unit_obs, d = 1, unique = true)),
    wide; unit = :unit, unit_obs = :unit_obs, known_sigma_eps = observation_sd,
)
long_fit = gllvm(
    :(value ~ 0 + response +
      latent(0 + response | unit, d = 1, unique = true) +
      latent(0 + response | unit_obs, d = 1, unique = true)),
    long; unit = :unit, unit_obs = :unit_obs, response = :response,
    known_sigma_eps = observation_sd,
)
between = extract_Sigma(wide_fit; level = :unit)
within = extract_Sigma(long_fit; level = :unit_obs)
training = predict(long_fit; format = :table)
```

Both fits use 432 measured values. Julia's prediction table keeps
the unit, observation record and response keys in input order.
To read fixed means, use `re_form = :zero` in Julia or
`re_form = ~0` in R.

Without a specified observation SD, Julia reports the combined
within-unit covariance. The explicit SD above matches R's
separate observation-variance convention on these data. Use
`include_observation = true` with Julia's within-unit covariance
report to add that variance back. Each record needs a complete
response vector, and at least one unit needs repeated records.

#### [Plot fitted response correlations](@id fitted-response-correlation-plot)

Use the [replicated Gaussian measurements](assets/replicated-gaussian.csv)
with one latent axis and response-specific variances at each tier. The
upper triangle shows between-unit correlations and the lower triangle
shows within-unit correlations. The diagonal is one and has no text
label. With a single fitted tier, both triangles show that tier.

```r
library(gllvmTMB)

wide <- read.csv("replicated-gaussian.csv")
names <- c("a", "b", "c")
sd <- max(1e-3 * stats::sd(as.matrix(wide[names])), 1e-6)
long <- do.call(rbind, lapply(names, function(name) {
  data.frame(unit = wide$unit, unit_obs = wide$unit_obs,
             response = name, value = wide[[name]])
}))
control <- gllvmTMBcontrol(n_init = 1L, init_jitter = 0, se = FALSE)
wide_fit <- gllvmTMB(
  responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = TRUE) +
    latent(1 | unit_obs, d = 1, unique = TRUE),
  wide, unit = "unit", unit_obs = "unit_obs", known_sigma_eps = sd, control = control,
  silent = TRUE
)
long_fit <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = TRUE) +
    latent(0 + response | unit_obs, d = 1, unique = TRUE),
  long, unit = "unit", unit_obs = "unit_obs", response = "response",
  known_sigma_eps = sd, control = control, silent = TRUE
)
stopifnot(abs(as.numeric(logLik(wide_fit) - logLik(long_fit))) < 1e-5)
matrix_plot <- plot(wide_fit)
ellipse_plot <- plot(long_fit, type = "correlation_ellipse")
stopifnot(nrow(attr(matrix_plot, "gllvmTMB_data")) == 9L,
          nrow(attr(ellipse_plot, "gllvmTMB_data")) == 480L)
ggplot2::ggsave("r-fitted-correlations.png", matrix_plot, width = 9, height = 6)
ggplot2::ggsave("r-fitted-correlation-ellipses.png", ellipse_plot, width = 9, height = 6)
```

```julia
using GLLVModels, DelimitedFiles, Statistics

raw, header = readdlm("replicated-gaussian.csv", ',', Any; header = true)
wide = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(raw))))
labels = ["a", "b", "c"]
sd = max(1e-3 * std(vec(Float64.(hcat(wide.a, wide.b, wide.c)))), 1e-6)
long = (; unit = repeat(wide.unit, 3), unit_obs = repeat(wide.unit_obs, 3),
         response = repeat(labels; inner = length(wide.unit)),
         value = vcat(wide.a, wide.b, wide.c))
wide_fit = gllvm(
    :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = true) +
      latent(1 | unit_obs, d = 1, unique = true)),
    wide; unit = :unit, unit_obs = :unit_obs, known_sigma_eps = sd,
)
long_fit = gllvm(
    :(value ~ 0 + response + latent(0 + response | unit, d = 1, unique = true) +
      latent(0 + response | unit_obs, d = 1, unique = true)),
    long; unit = :unit, unit_obs = :unit_obs, response = :response, known_sigma_eps = sd,
)
@assert abs(loglikelihood(wide_fit) - loglikelihood(long_fit)) < 1e-5
matrix_plot = GLLVModels.plot(wide_fit)
ellipse_plot = GLLVModels.plot(long_fit; type = :correlation_ellipse)
@assert length(matrix_plot.data) == 9 && length(ellipse_plot.data) == 480
open(io -> show(io, MIME"image/svg+xml"(), matrix_plot), "fitted-correlations.svg", "w")
open(io -> show(io, MIME"image/svg+xml"(), ellipse_plot), "fitted-correlation-ellipses.svg", "w")
```

![Fitted between-unit and within-unit correlation tiles](assets/fitted-correlations.svg)

![Fitted between-unit and within-unit correlation ellipses](assets/fitted-correlation-ellipses.svg)

The ellipse angle shows the sign and its shape shows the strength of
the correlation. The pinned R fit reaches a variance boundary on this
fixture. These figures display fitted point estimates.

#### [Draw fitted loadings and ordination](@id fit-loadings-ordination)

Use the wide and long Gaussian fits from the
[correlation plot example](@ref fitted-response-correlation-plot).
The loadings heatmap shows the raw fitted loadings in response order.
It includes both fitted tiers unless you request just one. A marked
cell indicates that its value was fixed in the model.

Ordination uses one fitted tier. By default the axes are rotated by
varimax, ordered by shared variance, and sign-anchored to a response.
The example anchors the first axis to response `a`. A rank-one fit
shows scores on a line and raw loadings on labeled stems. With two axes
the arrows are scaled for display. With three axes the plot shows three
axis pairs.

```r
loadings_plot <- plot(wide_fit, type = "loadings")
ordination_plot <- plot(long_fit, type = "ordination", level = "unit_obs",
                        anchor_traits = "a")
stopifnot(nrow(attr(loadings_plot, "gllvmTMB_data")) == 6L)
stopifnot(nrow(attr(ordination_plot, "gllvmTMB_data")$scores) == nrow(wide))
ggplot2::ggsave("r-fitted-loadings.png", loadings_plot, width = 9, height = 6)
ggplot2::ggsave("r-fitted-ordination.png", ordination_plot, width = 9, height = 6)
```

```julia
loadings_plot = GLLVModels.plot(wide_fit; type = :loadings)
ordination_plot = GLLVModels.plot(long_fit; type = :ordination, level = :unit_obs,
                                  anchor_traits = ["a"])
@assert length(loadings_plot.data) == 6
@assert length(ordination_plot.data.scores) == length(wide.unit)
open(io -> show(io, MIME"image/svg+xml"(), loadings_plot), "fitted-loadings.svg", "w")
open(io -> show(io, MIME"image/svg+xml"(), ordination_plot), "fitted-ordination.svg", "w")
```

![Raw fitted response loadings by tier](assets/fitted-loadings.svg)

![Fitted rank-one ordination for the observation-record tier](assets/fitted-ordination.svg)

On the checked Julia fits, use `rotation = :none` for the raw
orientation, or `standardize_loadings = true` to divide by the total
fitted response standard deviations at the plotted tier. These choices
affect the chart coordinates. The implied covariance stays the same
under orthogonal rotation.

#### [Draw integration indices and variance shares](@id fit-variance-views)

Use the same wide or long Gaussian fits. The integration plot puts
repeatability and the two communalities on one scale. Communality
compares shared and unique variance within each tier. The variance
plot compares all fitted variance components, including observation
variance. Repeatability in this example uses the two latent tiers.

```r
integration_plot <- plot(wide_fit, type = "integration")
communality_plot <- plot(long_fit, type = "communality")
variance_plot <- plot(long_fit, type = "variance")
stopifnot(nrow(attr(integration_plot, "gllvmTMB_data")) == 9L)
stopifnot(nrow(attr(communality_plot, "gllvmTMB_data")) == 12L)
stopifnot(nrow(attr(variance_plot, "gllvmTMB_data")) == 15L)
ggplot2::ggsave("r-fitted-integration.png", integration_plot, width = 8, height = 5)
ggplot2::ggsave("r-fitted-communality.png", communality_plot, width = 10, height = 5)
ggplot2::ggsave("r-fitted-variance.png", variance_plot, width = 8, height = 5)
```

```julia
integration_plot = GLLVModels.plot(wide_fit; type = :integration)
communality_plot = GLLVModels.plot(long_fit; type = :communality)
variance_plot = GLLVModels.plot(long_fit; type = :variance)
@assert length(integration_plot.data) == 9
@assert length(communality_plot.data) == 12
@assert length(variance_plot.data) == 15
for (name, figure) in ((:integration, integration_plot), (:communality, communality_plot),
                       (:variance, variance_plot))
    open(io -> show(io, MIME"image/svg+xml"(), figure), "fitted-$name.svg", "w")
end
```

![Fitted repeatability and communality indices](assets/fitted-integration.svg)

![Fitted communality and uniqueness by tier](assets/fitted-communality.svg)

![Fitted Gaussian variance partition](assets/fitted-variance.svg)

For integration and communality, the examples show fitted points.
When you have bootstrap intervals, pass the response-keyed
`boot` tables with `trait`, `lower`, and `upper` columns. R takes a
list of data frames and Julia takes a named tuple of column tables.
Use `repeatability`, `communality_B`, and `communality_W` as the table
names. Missing interval rows are marked by open rings.

#### [Simulate and inspect residuals for replicated Gaussian responses](@id replicated-gaussian-diagnostics)

The wide and long fits above support the same simulation and residual
workflow. Training simulations redraw the unit and observation-record
effects by default. Use `condition_on_RE = TRUE` in R or
`condition_on_RE = true` in Julia to keep both fitted effects.

```r
replicated_diagnostics <- lapply(list(wide = wide_fit, long = long_fit), function(fit) {
  list(draws = simulate(fit, nsim = 4, seed = 33),
       ranks = residuals(fit, type = "simulation_rank", nsim = 4, seed = 33,
                         condition_on_RE = FALSE, scale = "uniform"))
})
```

```julia
replicated_diagnostics = map((wide = wide_fit, long = long_fit)) do fit
    draws = simulate(fit; nsim = 4, seed = 33)
    ranks = GLLVModels.residuals(fit; type = :simulation_rank, nsim = 4, seed = 33,
                                condition_on_RE = false, scale = :uniform)
    (; draws, ranks = diagnostic_table(ranks))
end
```

Draw columns are replicates. Rows follow each fit's measured input
order, which can differ between wide and long layouts. The same seed
can therefore attach the observation noise to different rows. In Julia
the residual table includes the fitted unit and observation-record keys.
For marginal draws with a different R factor order, specify
`unit_levels` and `unit_obs_levels` in Julia. If loading anchors differ,
supply the R signs through `loading_signs = (unit = [1], unit_obs = [1])`,
using one sign per fitted axis.

Exact conditional Gaussian CDF residuals require a positive
`known_sigma_eps` on this Julia route. They warn because a
response-cell diagonal can absorb observation error. Use the
marginal simulation ranks above to inspect the full fitted model.

Fresh rows use a known record's fitted effects and add a unit effect
if the supplied unit was fitted. An unseen record is refused.
A missing record value keeps the unit effect. Omitting the entire
record column also gives a warning. For fixed-only Julia predictions,
add `rule = :gllvmtmb` to check supplied record labels as R does. Fresh simulations add observation noise around those
predictions.

#### [Read latent scores and loadings in both layouts](@id replicated-gaussian-ordination)

The replicated wide and long fits above both have a unit tier and an
observation-record tier. Scores have one row per fitted level and one
column per latent axis. Loadings have one row per response.

```r
replicated_axes <- lapply(list(wide = wide_fit, long = long_fit), function(fit) {
  list(unit = extract_ordination(fit, level = "unit"),
       record = extract_ordination(fit, level = "unit_obs"))
})
```

```julia
replicated_axes = map((wide = wide_fit, long = long_fit)) do fit
    (; unit = extract_ordination(fit; level = :unit),
       record = extract_ordination(fit; level = :unit_obs))
end
```

Use `getLV(fit; level = :unit, se = true)` in Julia or
`getLV(fit, level = "unit", se = TRUE)` in R for Wald standard errors
on unrotated scores when marginal curvature is available. These errors
include uncertainty in the fitted model parameters. Use `getLoadings`
or `extract_loadings` when you only need the loading matrix.

For a comparison with declared R factor levels, pass their order as
`level_order` in Julia. The default labels follow sorted levels. Julia
uses nonnegative loading anchors. Supply one sign per axis with
`loading_signs` to align a reference orientation. Varimax and promax
change the individual axes while preserving the fitted contribution
from the scores and loadings together.

#### [Compare variance shares and repeatability](@id replicated-gaussian-variance)

Read the between-unit and within-unit variance components of the
wide and long fits above. Variance partitioning includes the known
observation variance. The latent repeatability from `extract_ICC_site`
uses the unit and record covariances alone.

```r
replicated_variance <- lapply(list(wide = wide_fit, long = long_fit), function(fit) {
  list(shares = extract_proportions(fit, format = "wide"),
       repeatability = extract_ICC_site(fit))
})
```

```julia
replicated_variance = map((wide = wide_fit, long = long_fit)) do fit
    (; shares = extract_proportions(fit; format = :wide),
       repeatability = extract_ICC_site(fit))
end
```

Use `extract_repeatability` for the latent repeatability and its
log-odds Wald interval on a fit with usable marginal curvature.
`extract_communality(fit; level = :unit_obs)` in Julia and
`extract_communality(fit, level = "unit_obs")` in R report the
shared fraction within the record tier.

#### [Read ordination score uncertainty](@id ordination-uncertainty-display)

Use the [replicated Gaussian data](assets/replicated-gaussian.csv).
Add a deterministic unit-level signal to response `b` in this
example to keep the fitted variance components away from the
boundary. The wide and long formulas describe the same model.

```r
library(gllvmTMB)
measurements <- read.csv("replicated-gaussian.csv")
measurements$b <- measurements$b + 1.2 * sin(2.481 * as.integer(substring(measurements$unit, 2)))
obs_sd <- 0.001 * stats::sd(as.matrix(measurements[c("a", "b", "c")]))
stacked <- do.call(rbind, lapply(c("a", "b", "c"), function(name) {
  data.frame(unit = measurements$unit, unit_obs = measurements$unit_obs,
             response = name, value = measurements[[name]])
}))
control <- gllvmTMBcontrol(n_init = 1L, init_jitter = 0, se = TRUE)
wide_score_fit <- gllvmTMB(
  responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = TRUE) +
    latent(1 | unit_obs, d = 1, unique = TRUE),
  measurements, unit = "unit", unit_obs = "unit_obs",
  known_sigma_eps = obs_sd, control = control, silent = TRUE
)
long_score_fit <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = TRUE) +
    latent(0 + response | unit_obs, d = 1, unique = TRUE),
  stacked, unit = "unit", unit_obs = "unit_obs", response = "response",
  known_sigma_eps = obs_sd, control = control, silent = TRUE
)
unit_uncertainty <- ordination_uncertainty(wide_score_fit, level = "unit")
record_uncertainty <- ordination_uncertainty(long_score_fit, level = "unit_obs")
print(unit_uncertainty)
print(record_uncertainty)
stopifnot(all(is.finite(unit_uncertainty$cov)), all(is.finite(record_uncertainty$cov)))
```

```julia
using GLLVModels, DelimitedFiles, Statistics
raw, header = readdlm("replicated-gaussian.csv", ',', Any; header = true)
measurements = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(raw))))
b = [v + 1.2 * sin(2.481 * parse(Int, u[2:end])) for (u, v) in zip(measurements.unit, measurements.b)]
measurements = merge(measurements, (; b))
obs_sd = 0.001 * std(vec(Float64.(hcat(measurements.a, measurements.b, measurements.c))))
stacked = (; unit = repeat(measurements.unit, 3), unit_obs = repeat(measurements.unit_obs, 3),
           response = repeat(["a", "b", "c"]; inner = length(measurements.unit)),
           value = vcat(measurements.a, measurements.b, measurements.c))
wide_score_fit = gllvm(
    :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = true) +
      latent(1 | unit_obs, d = 1, unique = true)),
    measurements; unit = :unit, unit_obs = :unit_obs, known_sigma_eps = obs_sd,
)
long_score_fit = gllvm(
    :(value ~ 0 + response + latent(0 + response | unit, d = 1, unique = true) +
      latent(0 + response | unit_obs, d = 1, unique = true)),
    stacked; unit = :unit, unit_obs = :unit_obs, response = :response, known_sigma_eps = obs_sd,
)
unit_uncertainty = ordination_uncertainty(wide_score_fit; level = :unit)
record_uncertainty = ordination_uncertainty(long_score_fit; level = :unit_obs)
println(ordination_uncertainty(wide_score_fit; level = :unit, format = :text))
println(ordination_uncertainty(long_score_fit; level = :unit_obs, format = :text))
println(ordination_uncertainty(long_score_fit; level = :unit_obs, parm_uncertainty = false, format = :text))
@assert all(isfinite, unit_uncertainty.cov) && all(isfinite, record_uncertainty.cov)
```

Each covariance slice contains one unit or record's uncertainty
across axes. The checked R arrays and the Julia default both include
fitted-parameter uncertainty. The R printout describes conditioning
on the fitted parameters. In Julia, `parm_uncertainty = false` holds
those parameters fixed, and `format = :text` names the mode used.

#### [Draw an ordination from either data layout](@id replicated-gaussian-ordiplot)

Draw the observation-record scores and response loading arrows from
the wide and long fits above. Both fits have one latent axis per tier.

```r
for (layout in c("wide", "long")) {
  fit <- list(wide = wide_fit, long = long_fit)[[layout]]
  grDevices::svg(paste0(layout, "-ordination.svg"))
  tryCatch(ordiplot(fit, level = "unit_obs"), finally = grDevices::dev.off())
}
```

```julia
for (layout, fit) in pairs((wide = wide_fit, long = long_fit))
    figure = ordiplot(fit; level = :unit_obs)
    open("$(layout)-ordination.svg", "w") do io
        show(io, MIME"image/svg+xml"(), figure)
    end
end
```

Display the Julia figure directly in a notebook. Use `biplot = false`
in Julia or `biplot = FALSE` in R to show the scores alone. On an
unrotated fit with two or more axes, choose the displayed axes and
their order with `axes` and request score covariance ellipses with
`ellipse = true` in Julia or `ellipse = TRUE` in R. The probability
in `ellipse_level` defaults to 0.95. Use `getLV` and `getLoadings`
for the full fitted coordinates.

### [Use predictors of Gaussian latent scores](@id gaussian-latent-predictor)

Use the [matched table](assets/gaussian-latent-predictor.csv) for
both data layouts. Each unit has one value for each of three
responses and one predictor `x` for its latent score. A single
unit factor and shared Gaussian response variance are fitted.
In wide data, the order in `responses(...)` sets the fitted
response order for the loading and effect reports.

```r
library(gllvmTMB)
wide <- read.csv("gaussian-latent-predictor.csv")
long <- data.frame(unit = rep(wide$unit, 3),
                   response = rep(c("a", "b", "c"), each = nrow(wide)),
                   x = rep(wide$x, 3), value = c(wide$a, wide$b, wide$c))
wide_fit <- gllvmTMB(
  responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE, lv = ~x),
  wide, unit = "unit"
)
long_fit <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE, lv = ~x),
  long, unit = "unit", response = "response"
)
axis_effects <- extract_lv_effects(wide_fit)
response_effects <- extract_lv_effects(long_fit, type = "trait_effect", conf.level = 0.90)
mean_scores <- extract_ordination(long_fit, component = "mean")$scores
```

```julia
using DelimitedFiles, GLLVModels
data, _ = readdlm("gaussian-latent-predictor.csv", ',', Any; header = true)
wide = (unit = String.(data[:, 1]), x = Float64.(data[:, 2]),
        a = Float64.(data[:, 3]), b = Float64.(data[:, 4]), c = Float64.(data[:, 5]))
long = (unit = repeat(wide.unit, 3),
        response = repeat(["a", "b", "c"]; inner = length(wide.unit)),
        x = repeat(wide.x, 3), value = vcat(wide.a, wide.b, wide.c))
wide_fit = gllvm(
    :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false, lv = ~x)),
    wide; unit = :unit,
)
long_fit = gllvm(
    :(value ~ 0 + response + latent(0 + response | unit, d = 1, unique = false, lv = ~x)),
    long; unit = :unit, response = :response,
)
axis_effects = extract_lv_effects(wide_fit)
response_effects = extract_lv_effects(long_fit; type = :trait_effect, conf_level = 0.90)
mean_scores = extract_ordination(long_fit; component = :mean).scores
```

The default effect report describes the fitted axes. The response
effect combines the axis coefficient with its loading. It is
unchanged by an orthogonal rotation of the fitted axes. The Wald
bounds use local likelihood curvature.

Training predictions include the full fitted unit score. Fresh
rows for fitted units reuse those scores. A new unit receives the
response intercept, as does every row under explicit fixed-only
prediction (`re_form = ~0` in R or `re_form = :zero` in Julia).

#### [Use the default response-specific variances](@id gaussian-latent-predictor-unique)

Omit `unique` to estimate a separate unit variance for each
response alongside the shared loadings. With one measurement
per response and unit, the observation SD is fixed at one
thousandth of the pooled sample SD, with a floor of `1e-6`.
Supply a positive `known_sigma_eps` in either language to set
it explicitly. The unit covariance report leaves observation
variance out of the unit block.

```r
wide_unique <- gllvmTMB(
  responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, lv = ~x),
  wide, unit = "unit"
)
long_unique <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, lv = ~x),
  long, unit = "unit", response = "response"
)
unit_variance <- extract_Sigma(long_unique, part = "unique")$s
variance_shares <- VP(wide_unique)
```

```julia
wide_unique = gllvm(
    :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, lv = ~x)),
    wide; unit = :unit,
)
long_unique = gllvm(
    :(value ~ 0 + response + latent(0 + response | unit, d = 1, lv = ~x)),
    long; unit = :unit, response = :response,
)
unit_variance = extract_Sigma(long_unique; part = :unique).s
variance_shares = GLLVModels.VP(wide_unique)
```

`VP` partitions the shared loading variance, the response-specific
unit variance and the known observation variance. Conditional
predictions for fitted units include their response-specific
effects as well as their fitted scores. Use the explicit
`unique = false` formulas above for the shared-residual model.

### [Use predictors of Poisson latent scores](@id poisson-latent-predictor)

Use the [matched count table](assets/poisson-latent-predictor.csv)
for both layouts. The predictor `x` models the mean of the unit
score. The default `latent(...)` estimates shared loadings and
response-specific unit variances. Set `unique = false` in Julia
or `unique = FALSE` in R to fit the shared loadings alone.

```r
library(gllvmTMB)
wide <- read.csv("poisson-latent-predictor.csv")
long <- data.frame(unit = rep(wide$unit, 3),
                   response = rep(c("a", "b", "c"), each = nrow(wide)),
                   x = rep(wide$x, 3), value = c(wide$a, wide$b, wide$c))
wide_fit <- gllvmTMB(
  responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, lv = ~x),
  wide, family = poisson(), unit = "unit"
)
long_fit <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, lv = ~x),
  long, family = poisson(), unit = "unit", response = "response"
)
response_effects <- extract_lv_effects(long_fit, type = "trait_effect")
link_predictions <- predict(wide_fit)
expected_counts <- fitted(wide_fit)
```

```julia
using DelimitedFiles, Distributions, GLLVModels
data, _ = readdlm("poisson-latent-predictor.csv", ',', Any; header = true)
wide = (unit = String.(data[:, 1]), x = Float64.(data[:, 2]),
        a = Int.(data[:, 3]), b = Int.(data[:, 4]), c = Int.(data[:, 5]))
long = (unit = repeat(wide.unit, 3),
        response = repeat(["a", "b", "c"]; inner = length(wide.unit)),
        x = repeat(wide.x, 3), value = vcat(wide.a, wide.b, wide.c))
wide_fit = gllvm(
    :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, lv = ~x)),
    wide; family = Poisson(), unit = :unit,
)
long_fit = gllvm(
    :(value ~ 0 + response + latent(0 + response | unit, d = 1, lv = ~x)),
    long; family = Poisson(), unit = :unit, response = :response,
)
response_effects = extract_lv_effects(long_fit; type = :trait_effect)
link_predictions = predict(wide_fit)
expected_counts = fitted(wide_fit)
```

The default predictor is on the log scale. Use
`predict(fit; type = :response)` in Julia or
`predict(fit, type = "response")` in R for expected counts with
row labels. For these fits, fresh rows at a fitted unit reuse its
fitted effects. An unseen unit gets the response intercept on the
log scale. Regular fitted predictions include the shared score
and any response-specific unit effect.

The default unit covariance report includes the count-scale
approximation translated to the log scale. Use
`extract_Sigma(fit; link_residual = :none)` in Julia or
`extract_Sigma(fit, link_residual = "none")` in R for the
fitted unit covariance alone.

### [Use predictors of NB2 latent scores](@id nb2-latent-predictor)

Use the [same count table](assets/nb2-latent-predictor.csv) for
both layouts. The model estimates a separate NB2 size for each
response. A response's size governs its extra count variation
around the conditional mean. The default unit term also fits a
response-specific variance on the log scale.

```r
library(gllvmTMB)
wide <- read.csv("nb2-latent-predictor.csv")
long <- data.frame(unit = rep(wide$unit, 4),
                   response = rep(c("a", "b", "c", "d"), each = nrow(wide)),
                   x = rep(wide$x, 4),
                   value = c(wide$a, wide$b, wide$c, wide$d))
wide_fit <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, lv = ~x),
  wide, family = nbinom2(), unit = "unit"
)
long_fit <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, lv = ~x),
  long, family = nbinom2(), unit = "unit", response = "response"
)
expected_counts <- fitted(wide_fit)
unit_covariance <- extract_Sigma(long_fit, link_residual = "none")
```

```julia
using DelimitedFiles, GLLVModels
data, _ = readdlm("nb2-latent-predictor.csv", ',', Any; header = true)
wide = (unit = String.(data[:, 1]), x = Float64.(data[:, 2]),
        a = Int.(data[:, 3]), b = Int.(data[:, 4]),
        c = Int.(data[:, 5]), d = Int.(data[:, 6]))
long = (unit = repeat(wide.unit, 4),
        response = repeat(["a", "b", "c", "d"]; inner = length(wide.unit)),
        x = repeat(wide.x, 4), value = vcat(wide.a, wide.b, wide.c, wide.d))
wide_fit = gllvm(
    :(responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, lv = ~x)),
    wide; family = nbinom2(), unit = :unit,
)
long_fit = gllvm(
    :(value ~ 0 + response + latent(0 + response | unit, d = 1, lv = ~x)),
    long; family = nbinom2(), unit = :unit, response = :response,
)
expected_counts = fitted(wide_fit)
unit_covariance = extract_Sigma(long_fit; link_residual = :none)
```

`predict` defaults to the log scale. Request the response scale
for expected counts with row labels. Set `unique = false` in
Julia or `unique = FALSE` in R to omit the response-specific
unit variance while still fitting a separate NB2 size per
response. The default covariance report adds a log-scale
residual from each fitted NB2 size. The explicit
`link_residual` option above reports only the fitted unit covariance.

#### [Check an NB2 latent predictor fit](@id nb2-latent-diagnostics)

Run the fitted report on the long or wide fit above. The optimizer
can stop successfully at the Poisson limit, where a very large NB2
size makes extra count variation hard to estimate. The separate
convergence and response-specific rows expose that case.

```r
wide_check <- check_gllvmTMB(wide_fit, laplace_accuracy = FALSE)
long_check <- check_gllvmTMB(long_fit, laplace_accuracy = FALSE)
long_check[grep("^boundary_phi_nbinom2_", long_check$component), ]
```

```julia
wide_check = check_gllvmTMB(wide_fit; format = :table)
long_check = check_gllvmTMB(long_fit; format = :table)
size_rows = startswith.(long_check.component, "boundary_phi_nbinom2_")
(; response_check = long_check.component[size_rows],
   status = long_check.status[size_rows], size = long_check.value[size_rows])
```

The Julia table covers the fitted score, observed information,
standard-error availability, and the unit variance and NB2 size
checks. Its optimizer row reports Julia's Boolean flag. The native
Julia report is available with `check_gllvmTMB(long_fit)`.
Standard errors can be disabled with `se = false` while keeping
the fitted convergence and boundary checks.

### [Fit an independent Gaussian unit diagonal](@id independent-gaussian)

Use the [four-response Gaussian table](assets/gaussian-unit-effect-sd.csv)
with one measured cell per response and unit. The default `indep()` model
estimates one unit-level variance per response. Use `common = true` in
Julia or `common = TRUE` in R to estimate a shared variance. Both layouts
fit a separate intercept per response and use the same small fixed
observation SD.

A long formula using the legacy `scalar(0 + response | unit)` spelling
still fits the common-variance model and emits a compatibility warning.
Use the explicit `indep(..., common = true)` form in Julia or
`indep(..., common = TRUE)` in R for both layouts.

```r
library(gllvmTMB)

wide <- read.csv("gaussian-unit-effect-sd.csv")
labels <- c("a", "b", "c", "d")
long <- do.call(rbind, lapply(labels, function(label) {
  data.frame(unit = wide$id, response = label, value = wide[[label]])
}))
wide_fit <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + indep(1 | id), wide, unit = "id"
)
long_fit <- gllvmTMB(
  value ~ 0 + response + indep(0 + response | unit),
  long, unit = "unit", response = "response"
)
common_fit <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + indep(1 | id, common = TRUE), wide, unit = "id"
)
VP(wide_fit)
getREsd(long_fit, block = "diag_unit")
```

```julia
using DelimitedFiles, GLLVModels

values, _ = readdlm("gaussian-unit-effect-sd.csv", ',', Float64; header = true)
wide = (id = Int.(values[:, 1]), a = values[:, 2], b = values[:, 3],
        c = values[:, 4], d = values[:, 5])
long = (unit = repeat(wide.id, 4),
        response = repeat(["a", "b", "c", "d"]; inner = length(wide.id)),
        value = vcat(wide.a, wide.b, wide.c, wide.d))
wide_fit = gllvm(:(responses(a, b, c, d) ~ 1 + indep(1 | id)), wide; unit = :id)
long_fit = gllvm(
    :(value ~ 0 + response + indep(0 + response | unit)),
    long; unit = :unit, response = :response,
)
common_fit = gllvm(
    :(responses(a, b, c, d) ~ 1 + indep(1 | id, common = true)), wide; unit = :id,
)
GLLVModels.VP(wide_fit)
getREsd(long_fit; block = "diag_unit")
```

The variance partition has columns `diag_B` and `residual`.
The two variance specifications estimate eight and five parameters,
respectively, on the 256 measured cells. Use `dof_residual` in Julia
or `df.residual` in R for the remaining degrees of freedom. If a
variance lands at zero, Julia warns when you request unit-effect standard
deviations. Correlations involving that response are undefined. In the
constant-response example, pinned R estimated a tiny positive variance
and reported zero correlations.

The long example uses string response labels. Julia sorts observed
labels. Matching R's declared factor order and unused-level check
remains open.

### [Fit a full Gaussian unit covariance with a known observation SD](@id known-scale-gaussian-dep)

Use the [four-response Gaussian table](assets/gaussian-unit-effect-sd.csv)
with one measurement per response and unit. The `dep()` term estimates
a full covariance across responses at the unit level. Supply
`known_sigma_eps` when the observation SD is known. With one response
vector per unit, the measurements identify the sum of the two
covariances. The known observation SD identifies the unit component.

```r
library(gllvmTMB)

wide <- read.csv("gaussian-unit-effect-sd.csv")
long <- do.call(rbind, lapply(c("a", "b", "c", "d"), function(label) {
  data.frame(unit = wide$id, response = label, value = wide[[label]])
}))
wide_fit <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + dep(1 | id), wide,
  unit = "id", known_sigma_eps = 0.30
)
long_fit <- gllvmTMB(
  value ~ 0 + response + dep(0 + response | unit), long,
  response = "response", unit = "unit", known_sigma_eps = 0.30
)
extract_Sigma(wide_fit, level = "unit")$Sigma
VP(long_fit)
```

```julia
using DelimitedFiles, GLLVModels

values, _ = readdlm("gaussian-unit-effect-sd.csv", ',', Float64; header = true)
wide = (id = Int.(values[:, 1]), a = values[:, 2], b = values[:, 3],
        c = values[:, 4], d = values[:, 5])
long = (unit = repeat(wide.id, 4),
        response = repeat(["a", "b", "c", "d"]; inner = length(wide.id)),
        value = vcat(wide.a, wide.b, wide.c, wide.d))
wide_fit = gllvm(
    :(responses(a, b, c, d) ~ 1 + dep(1 | id)), wide;
    unit = :id, known_sigma_eps = 0.30,
)
long_fit = gllvm(
    :(value ~ 0 + response + dep(0 + response | unit)), long;
    response = :response, unit = :unit, known_sigma_eps = 0.30,
)
extract_Sigma(wide_fit; level = :unit).Sigma
GLLVModels.VP(long_fit)
```

The four response intercepts and ten unit covariance coordinates give
14 fitted parameters on 256 measurements. The variance partition has
columns `rr_B` and `residual`. The residual column uses the supplied
observation variance. These examples cover point estimates with complete
unweighted data. A singular fitted unit covariance can still give a
finite likelihood because the observation variance is positive.
Random-effect uncertainty and the omitted-scale fit remain open.

#### Predict on training rows and new units

Both packages include fitted unit effects on training rows. Use
`re_form = ~0` in R or `re_form = :zero` in Julia for response
intercepts alone. The Gaussian link and response scales coincide.
When you request training standard errors, both packages report
uncertainty in the fixed mean while holding unit effects at their
fitted values.

```r
wide_training <- predict(wide_fit, se.fit = TRUE)
long_fixed <- predict(long_fit, re_form = ~0, se.fit = TRUE)
new_units <- data.frame(
  unit = c(wide$id[4], max(wide$id) + 1L),
  response = c("d", "d")
)
long_new <- predict(long_fit, newdata = new_units)
```

```julia
wide_training = predict(wide_fit; format = :r_table, se_fit = true)
long_fixed = predict(long_fit; re_form = :zero, format = :r_table, se_fit = true)
new_units = (unit = [wide.id[4], maximum(wide.id) + 1], response = ["d", "d"])
long_new = predict(long_fit; newdata = new_units, format = :r_table)
```

New data are stacked, with the fitted grouping column and known
response labels. A seen unit uses its fitted effect. An unseen or
missing unit uses the response intercept. Fixed-only prediction can
omit the grouping column. Rows with a missing response label have a
missing estimate. New-data standard errors are unavailable.
Native Julia training predictions are response-by-unit matrices.
The R table view preserves the shuffled long input order and its
label column. Use `fitted(fit; format = :r_vector)` in Julia to
get the training means in the same order as R's `fitted(fit)`. The
R table view replaces an existing `est` column in new data. For wide training reports both R builds use `trait`.

#### Check conditional Gaussian residuals

For a complete known-SD fit, the default residual report evaluates
the Gaussian CDF at each measured value under its conditional
training prediction. The normal scale applies the inverse normal CDF.
The uniform scale reports the probability directly. Both clip tail
probabilities at machine epsilon before the final transformation.

```r
wide_residuals <- residuals(wide_fit)
long_residuals <- residuals(long_fit, scale = "uniform", trait = "b")
```

```julia
wide_residuals = diagnostic_table(residuals(wide_fit))
long_residuals = diagnostic_table(
    residuals(long_fit; scale = :uniform, response = "b"),
)
```

The `.row` column refers to the training input. Filtering by response
retains the original row numbers. A seed is recorded when supplied.
These Gaussian CDF values are deterministic. Fit-health reports
measure a different diagnostic.

#### Simulate responses and check their ranks

Conditional training simulation holds the fitted unit effects fixed.
Each output column is one replicate in input row order. A simulation
on stacked new rows uses the corresponding fitted predictions.

```r
wide_draws <- simulate(
  wide_fit, nsim = 3, seed = 31, condition_on_RE = TRUE
)
long_ranks <- residuals(
  long_fit, type = "simulation_rank", scale = "uniform",
  nsim = 7, seed = 31, trait = "b"
)
```

```julia
wide_draws = simulate(
    wide_fit; nsim = 3, seed = 31, condition_on_RE = true,
)
long_ranks = diagnostic_table(residuals(
    long_fit; type = :simulation_rank, scale = :uniform,
    nsim = 7, seed = 31, response = "b",
))
```

Simulation-rank residuals default to conditional draws. The rank
uniforms use seed plus one after selecting the requested responses.
Filtering a completed report can therefore give different uniforms
from requesting the same responses directly.

Training simulation itself defaults to marginal draws, which redraw
the unit effects. Julia uses a lower factor with nonnegative diagonal.
R can fit different loading signs at the same covariance, which
changes the values drawn at the same seed. To replay a particular R
fit's marginal draw stream, supply those signs as
`loading_signs`. Pass `unit_levels` when the R fit uses a
different factor level order.

#### Draw predictive checks

The default Q–Q plot uses exact conditional Gaussian residuals.
Select simulation ranks for a Q–Q plot based on fitted-model draws.
Density overlays pool the simulated values for each response. Grouped
checks compare the observed statistic with a simulated median and
central 95% interval for each response.

```r
wide_qq <- predictive_check(
  wide_fit, residual_type = "simulation_rank", trait = "b", nsim = 7, seed = 31
)
long_density <- predictive_check(
  long_fit, type = "dens_overlay", trait = "b", nsim = 7, seed = 31
)
long_grouped <- predictive_check(
  long_fit, type = "stat_grouped", nsim = 7, seed = 31
)
print(wide_qq)
print(long_density)
print(long_grouped)
```

```julia
wide_qq = predictive_check(
    wide_fit; residual_type = :simulation_rank, response = "b", nsim = 7, seed = 31,
)
long_density = predictive_check(
    long_fit; type = :dens_overlay, response = "b", nsim = 7, seed = 31,
)
long_grouped = predictive_check(
    long_fit; type = :stat_grouped, nsim = 7, seed = 31,
)
display(wide_qq)
display(long_density)
display(long_grouped)
```

Replace `wide_fit` or `long_fit` with either fitted layout for any
of the three plots. `display` draws inline in Julia notebooks that
support SVG. Use Julia's `diagnostic_table(plot)` to inspect the source
values. R's plot selector uses the established `trait` argument. The
count rootogram requires a count response.

#### Check fit health and fixed-mean uncertainty

Use `vcov` to compare the intercept covariance across responses.
With known observation SD and one response vector per unit, it is
the fitted marginal covariance divided by the number of units.
This block remains available when the unit covariance reaches
its boundary.

```r
wide_mean_covariance <- vcov(wide_fit)
long_mean_correlations <- vcov(long_fit, corr = TRUE)
wide_health <- check_gllvmTMB(wide_fit)
long_health <- check_gllvmTMB(long_fit)
```

```julia
wide_mean_covariance = vcov(wide_fit)
long_mean_correlations = vcov(long_fit; corr = true)
wide_health = check_gllvmTMB(wide_fit)
long_health = check_gllvmTMB(long_fit)
```

Julia also returns a fixed-mean SE table from `standard_errors(fit)`.
Its curvature flag describes that block. The fit-health table
reports the full working-scale information for an interior fit.
At a binding covariance floor Julia leaves the full curvature
fields missing. R can report a full-rank numerical Hessian at a
near-boundary estimate.

Julia's fit is closed-form, so optimizer exit codes and restart
fields are missing. Compare the score to its threshold on each
fitted model. Use `check_gllvmTMB(fit; se = false)` to omit the
curvature and SE fields from Julia's report. R's fit-time
`gllvmTMBcontrol(se = FALSE)` skips the stored uncertainty report.

#### Profile fixed response means

These known-SD fits use likelihood-ratio intervals for the fixed
response means by default. List ready targets before selecting an
interval. The packed unit loading coordinates carry a rotation
ambiguity and require a separate identification convention for profiling.

```r
wide_targets <- profile_targets(wide_fit, ready_only = TRUE)
wide_profile <- confint(wide_fit, parm = "b_fix[2]", level = 0.90)
long_wald <- confint(long_fit, parm = "b_fix[2]", method = "wald", level = 0.90)
```

```julia
wide_targets = profile_targets(wide_fit; ready_only = true)
wide_profile = confint(wide_fit; parm = "b_fix[2]", level = 0.90, format = :matrix)
long_wald = confint(long_fit; parm = "b_fix[2]", method = :wald, level = 0.90, format = :matrix)
```

Both layouts profile the remaining means and the unit covariance at
each candidate value. Julia solves the likelihood cutoff directly.
R interpolates from its fitted profile, so endpoints may differ
slightly. The usual Julia Gaussian latent fit continues to default to
Wald intervals. R can profile these means after skipping standard
errors. Julia obtains fixed-mean SEs from the fitted covariance.
Julia uses a nonnegative-diagonal factor to display packed loadings.

#### Inspect the fixed-mean profile curve

Use `confint_inspect` to see the profile points, likelihood cutoff,
and interval comparisons. A restricted range can leave one side
without a cutoff crossing. The report then leaves that bound missing.

```r
wide_inspection <- confint_inspect(wide_fit, "b_fix[2]", level = 0.90)
long_inspection <- confint_inspect(
  long_fit, "b_fix[2]", level = 0.90, parm.range = c(-Inf, 2.1)
)
print(long_inspection)
plot(wide_inspection$plot)
plot(long_inspection$plot)
```

```julia
wide_inspection = confint_inspect(wide_fit, "b_fix[2]"; level = 0.90)
long_inspection = confint_inspect(
    long_fit, "b_fix[2]"; level = 0.90, parm_range = (-Inf, 2.1),
)
display(long_inspection)
display(wide_inspection.plot)
display(long_inspection.plot)
```

The inspection report interpolates the cutoff from the sampled points.
Use `confint` in Julia for bounds that solve the cutoff directly.
Use `se = false` on the Julia inspection to omit the Wald comparison.
In R that comparison is absent when the fit skipped standard errors.
The plot displays inline in Julia notebooks with SVG support.

### Profile a Gaussian coefficient by name or contrast

Use the keyword form of `tmbprofile_wrapper` for a complete wide
Gaussian model with response columns `a`, `b`, and `c` in `wide`.
The example uses one unit latent axis and a common observation SD.

```r
fit <- gllvmTMB(
  responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  wide, unit = "unit"
)
second <- tmbprofile_wrapper(fit, name = "b_fix", which = 2L, level = 0.90)
scale <- tmbprofile_wrapper(fit, name = "log_sigma_eps", transform = exp, level = 0.90)
contrast <- tmbprofile_wrapper(fit, lincomb = c(1, -1, 0, 0, 0, 0, 0), level = 0.90)
```

```julia
fit = gllvm(
    :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    wide; unit = :unit,
)
second = tmbprofile_wrapper(fit; name = "b_fix", which = 2, level = 0.90)
scale = tmbprofile_wrapper(fit; name = "log_sigma_eps", transform = exp, level = 0.90)
contrast = tmbprofile_wrapper(fit; lincomb = [1, -1, 0, 0, 0, 0, 0], level = 0.90)
```

For the same model in long form, retain the fitted response grid
and design in Julia so the profile can reuse them.

```r
stacked <- stack(wide[c("a", "b", "c")])
long_data <- data.frame(
  unit = rep(wide$unit, times = 3L), response = stacked$ind, value = stacked$values
)
fit_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
  long_data, response = "response", unit = "unit"
)
second_long <- tmbprofile_wrapper(fit_long, name = "b_fix", which = 2L, level = 0.90)
scale_long <- tmbprofile_wrapper(fit_long, name = "log_sigma_eps", transform = exp, level = 0.90)
contrast_long <- tmbprofile_wrapper(fit_long, lincomb = c(1, -1, 0, 0, 0, 0, 0), level = 0.90)
```

```julia
long_data = (
    unit = repeat(wide.unit, 3),
    response = repeat(["a", "b", "c"]; inner = length(wide.unit)),
    value = vcat(wide.a, wide.b, wide.c),
)
fit_long = gllvm(@formula(value ~ 1), long_data;
                 K = 1, response = :response, unit = :unit, keep_data = true)
second_long = tmbprofile_wrapper(fit_long; name = "b_fix", which = 2, level = 0.90)
scale_long = tmbprofile_wrapper(fit_long; name = "log_sigma_eps", transform = exp, level = 0.90)
contrast_long = tmbprofile_wrapper(fit_long; lincomb = [1, -1, 0, 0, 0, 0, 0], level = 0.90)
```

The contrast weights the first two response means by 1 and −1 and
gives all other fitted coordinates weight zero. The estimate and
endpoints for `scale` use SD units. Use `parm.range` in R or
`parm_range` in Julia to bound the search on the working scale.
A side without a cutoff crossing has a missing endpoint.

### Report standard errors from the fitted Gaussian model

R's `standard_errors(fit)` returns a fitted object with a standard-error
report. It can fill in that report when the model was fitted with
`gllvmTMBcontrol(se = FALSE)` and its TMB object is still available.
Use `sqrt(diag(vcov(standard_errors(fit))))` for the fixed-effect
standard errors.

Julia's `standard_errors(fit)` returns a table containing the parameter
names, estimates, standard errors and a Hessian check. On the wide
Gaussian fit above, read the fixed-effect standard errors with
`standard_errors(fit).se[1:length(coef(fit))]`. For a complete long
Gaussian formula fit, set `keep_data = true` to retain the inputs.
The masked Gaussian route reuses the retained response grid and mask.

Using the two matched fits above, the same standard-error call
extracts the fixed-effect standard errors in each layout.

```r
fixed_se <- sqrt(diag(vcov(standard_errors(fit))))
fixed_se_long <- sqrt(diag(vcov(standard_errors(fit_long))))
```

```julia
fixed_se = standard_errors(fit).se[1:length(coef(fit))]
fixed_se_long = standard_errors(fit_long).se[1:length(coef(fit_long))]
```

For a retained Gaussian intercept-only prior-table fit, the table
reports local uncertainty from the curvature of the fitted likelihood
and prior together. The Gaussian residual-SD estimate is on its natural
scale and its standard error is on the log scale.

### Summarize and compare fitted Gaussian models

Download the [three simulated Gaussian responses](assets/gaussian-model-comparison.csv).
The two candidate fits use the same measurements and separate response
intercepts. Only the latent rank changes.

```r
library(gllvmTMB)
data <- read.csv("gaussian-model-comparison.csv")
one <- gllvmTMB(
  responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = FALSE),
  data = data, unit = "id"
)
two <- gllvmTMB(
  responses(a, b, c) ~ 1 + latent(1 | id, d = 2, unique = FALSE),
  data = data, unit = "id"
)
report <- summary(one)
fixed <- tidy(one, effects = "fixed", conf.int = TRUE, conf.level = 0.90)
comparison <- anova(one, two)
```

```julia
using GLLVModels, DelimitedFiles
rows = readdlm("gaussian-model-comparison.csv", ',', Float64; skipstart = 1)
data = (; id = Int.(rows[:, 1]), a = rows[:, 2], b = rows[:, 3], c = rows[:, 4])
one = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = false)),
            data; unit = :id)
two = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | id, d = 2, unique = false)),
            data; unit = :id)
report = summary(one)
fixed = tidy(one; effects = :fixed, conf_int = true, conf_level = 0.90)
comparison = anova(one, two)
```

Use the same responses in long data to run the same comparison. In
Julia, retain the training data so the report can use the original
measurements and verify that the models were fitted on the same rows.

```r
long <- data.frame(
  unit = rep(data$id, 3),
  response = rep(c("a", "b", "c"), each = nrow(data)),
  value = c(data$a, data$b, data$c)
)
one_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
  data = long, response = "response", unit = "unit"
)
two_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE),
  data = long, response = "response", unit = "unit"
)
report_long <- summary(one_long)
fixed_long <- tidy(one_long, effects = "fixed", conf.int = TRUE, conf.level = 0.90)
comparison_long <- anova(one_long, two_long)
```

```julia
long = (
    unit = repeat(data.id, 3),
    response = repeat(["a", "b", "c"]; inner = length(data.id)),
    value = vcat(data.a, data.b, data.c),
)
one_long = gllvm(@formula(value ~ 1), long;
                 K = 1, response = :response, unit = :unit, keep_data = true)
two_long = gllvm(@formula(value ~ 1), long;
                 K = 2, response = :response, unit = :unit, keep_data = true)
report_long = summary(one_long; report = true)
fixed_long = tidy(one_long; effects = :fixed, conf_int = true, conf_level = 0.90)
comparison_long = anova(one_long, two_long)
```

Julia returns its own report and table types. Both layouts use the default
chi-bar-square approximation for a single added latent axis. Here the
second axis adds two loading coordinates. The approximation treats
their boundary contributions as independent. Use `test = "none"` in R
or `test = :none` in Julia to report the likelihood
comparison without p-values. R withholds a p-value when an
intercept-only model is compared with a model that has a latent term.
The ordinary Julia comparison also reports the likelihood ratio
and withholds a p-value for this step.

### Fit a Gaussian model with no latent term

These formulas fit one intercept per response, a common slope and a
shared residual standard deviation. A missing measurement in one
response leaves the unit's other measurements in the fit. Use long data
with one measurement per row, or start with a wide table and mask the
same response cells. In the wide Julia call, pass the response matrix
and the unit-level predictor table separately.

```r
library(gllvmTMB)
n <- nrow(data)
long <- data.frame(
  unit = rep(data$id, 3),
  response = rep(c("a", "b", "c"), each = n),
  value = c(data$a, data$b, data$c),
  x = rep(sin(data$id / 5), 3)
)
long$value[long$unit %% 6L == 0L & long$response != "b"] <- NA_real_
fit <- gllvmTMB(
  value ~ 0 + response + x, long,
  unit = "unit", response = "response",
  missing = miss_control(response = "include")
)
fixed <- tidy(fit, effects = "fixed")
```

```julia
using GLLVModels
n = length(data.id)
unit = repeat(data.id; outer = 3)
response = repeat(["a", "b", "c"]; inner = n)
value = Union{Missing,Float64}[vcat(data.a, data.b, data.c)...]
value[(unit .% 6 .== 0) .& (response .!= "b")] .= missing
long = (; unit, response, value, x = repeat(sin.(data.id ./ 5); outer = 3))
fit = gllvm(@formula(value ~ 1 + x), long; K = 0, keep_data = true,
            unit = :unit, response = :response)
fixed = tidy(fit)
```

Julia adds separate response intercepts for the formula intercept. The
explicit R term `0 + response` selects the same intercepts. Both
likelihoods count only measured cells.

For the wide R fit, keep one row per unit and mask the same response cells.
`shared(x)` gives the three responses one fitted slope.

```r
wide <- transform(data, unit = id, x = sin(id / 5))
wide[wide$unit %% 6L == 0L, c("a", "c")] <- NA_real_
fit_wide <- gllvmTMB(
  responses(a, b, c) ~ 1 + shared(x), wide, unit = "unit",
  missing = miss_control(response = "include")
)
fixed_wide <- tidy(fit_wide, effects = "fixed")
```

```julia
wide = (; unit = data.id, a = data.a, b = data.b, c = data.c, x = sin.(data.id ./ 5))
Y_wide = Matrix{Union{Missing,Float64}}(permutedims(hcat(wide.a, wide.b, wide.c)))
Y_wide[[1, 3], wide.unit .% 6 .== 0] .= missing
fit_wide = gllvm(@formula(value ~ 1 + x), Y_wide, (; x = wide.x); K = 0)
fixed_wide = coef(fit_wide)
```

The Julia wide coefficient vector follows the rows of `Y_wide`: the
three response intercepts come first and the common slope comes last.
`nobs(fit_wide, Y_wide)` counts the measured cells.

### [Check Gaussian residuals by response](@id check-gaussian-residuals-by-response)

Continue with the masked Gaussian fit above. Extract the report in data
order and draw a normal Q–Q panel for each response.

```r
report <- residuals(fit, type = "randomized_quantile", seed = 412)
rows <- diagnostic_table(report)
counts <- diagnostic_table(report, table = "row_status")
qq <- predictive_check(fit, type = "rq_qq", seed = 412)
health <- diagnostic_table(qq, table = "check_gllvmTMB")
```

```julia
report = residuals(fit; type = :randomized_quantile, seed = 412)
rows = diagnostic_table(report)
counts = diagnostic_table(report; table = :row_status)
qq = predictive_check(fit; type = :rq_qq, seed = 412)
health = diagnostic_table(qq; table = :check_gllvmTMB)
```

The paired rank-zero fit agrees on the measured residuals and Q–Q points.
Both reports keep the missing response rows and the plot omits those
points. Julia reports five comparable fit-health checks in a column
table. R's table also includes TMB optimizer and restart information.
On a wide Gaussian fit, the ordinary Julia `residuals(fit)` call still
returns a matrix.

### [Fit a single Gaussian kernel source](@id fit-single-kernel)

Each measurement unit has four responses and belongs to one cluster.
Several units can share a cluster. The rows of the known kernel `K`
are clusters, so they are distinct from the measurement-unit rows of
`wide`. The fits below use a common slope for `x`, per-response
intercepts and an independent kernel variance for each response.
Use `shared(x)` in a wide formula for a common slope. A bare wide
`x` gives one slope per response.

```r
library(gllvmTMB)
fit <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + shared(x) + kernel_indep(cluster, K = K, name = "cross", rho = 0.55),
  data = wide, unit = "unit"
)
```

```julia
using GLLVModels
fit = gllvm(
    :(responses(a, b, c, d) ~ 1 + shared(x) + kernel_indep(cluster, K, name = "cross", rho = 0.55)),
    wide; unit = :unit, kernel_env = (; K), kernel_labels,
)
```

With a long table, use `unit` for the measurement-unit ID and
`response` for the label beside each measured `value`. The fixed
formula below gives the same per-response intercepts and common
covariate slope.

```r
fit_long <- gllvmTMB(
  value ~ 0 + response + x + kernel_indep(cluster, K = K, name = "cross", rho = 0.55),
  data = long, unit = "unit", response = "response"
)
```

```julia
fit_long = gllvm(
    :(value ~ 0 + response + x + kernel_indep(cluster, K, name = "cross", rho = 0.55)),
    long; unit = :unit, response = :response, kernel_env = (; K), kernel_labels,
)
```

Julia's `kernel_env` supplies the matrix bound to `K` in the quoted
formula. Give `kernel_labels` in matrix order. If omitted, Julia
uses the sorted cluster IDs. Both fits apply the fixed `rho` to the
off-diagonal entries of the supplied kernel and keep its diagonal.

Choose `kernel_latent(cluster, K, d = 2)` for a rank-two response
covariance or `kernel_dep(cluster, K)` for a full response covariance.
Use `kernel_indep(cluster, K, common = true)` for a shared variance.
This Julia formula route covers complete Gaussian data and fixed
kernel strength. Estimating `rho` through the formula is a separate
fitting route.

### [Fit independent phylogenetic variances](@id phylo-indep-matrix)

The [response table](assets/phylo-indep-responses.csv) has four Gaussian
responses per measurement unit. The labelled
[covariance matrix](assets/phylo-indep-covariance.csv) connects the
clusters. `phylo_indep()` fits a separate variance for each response.
The wide example supplies a precision as `Ainv`; the long example supplies
its covariance as `vcv`. Both fit the same model.

```r
library(gllvmTMB)
wide <- read.csv("phylo-indep-responses.csv")
V <- as.matrix(read.csv("phylo-indep-covariance.csv", check.names = FALSE))
rownames(V) <- colnames(V)
Q <- solve(V)
long <- data.frame(unit = rep(wide$unit, each = 4),
                   cluster = rep(wide$cluster, each = 4),
                   response = rep(c("a", "b", "c", "d"), times = nrow(wide)),
                   x = rep(wide$x, each = 4),
                   value = as.vector(t(as.matrix(wide[c("a", "b", "c", "d")]))))
wide_fit <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + shared(x) + phylo_indep(1 | cluster, Ainv = Q, rho = 0.55),
  wide, unit = "unit", cluster = "cluster"
)
long_fit <- gllvmTMB(
  value ~ 0 + response + x + phylo_indep(0 + response | cluster, vcv = V, rho = 0.55),
  long, unit = "unit", response = "response", cluster = "cluster"
)
response_covariance <- extract_Omega(long_fit, tiers = "phy", link_residual = "none")
```

```julia
using DelimitedFiles, GLLVModels, LinearAlgebra
data, _ = readdlm("phylo-indep-responses.csv", ',', Any; header = true)
wide = (unit = Int.(data[:, 1]), cluster = String.(data[:, 2]), x = Float64.(data[:, 3]),
        a = Float64.(data[:, 4]), b = Float64.(data[:, 5]),
        c = Float64.(data[:, 6]), d = Float64.(data[:, 7]))
V, header = readdlm("phylo-indep-covariance.csv", ',', Float64; header = true)
kernel_labels = String.(vec(header))
Q = inv(Symmetric(V))
long = (unit = repeat(wide.unit; inner = 4), cluster = repeat(wide.cluster; inner = 4),
        response = repeat(["a", "b", "c", "d"]; outer = length(wide.unit)),
        x = repeat(wide.x; inner = 4),
        value = vec(permutedims(hcat(wide.a, wide.b, wide.c, wide.d))))
wide_fit = gllvm(
    :(responses(a, b, c, d) ~ 1 + shared(x) + phylo_indep(1 | cluster, Ainv = Q, rho = 0.55)),
    wide; unit = :unit, kernel_env = (; Q), kernel_labels,
)
long_fit = gllvm(
    :(value ~ 0 + response + x + phylo_indep(0 + response | cluster, vcv = V, rho = 0.55)),
    long; unit = :unit, response = :response, kernel_env = (; V), kernel_labels,
)
response_covariance = extract_Omega(long_fit; tiers = ["phy"], link_residual = :none,
                                    response_names = ["a", "b", "c", "d"])
```

`A` is an alias for the covariance. Use `common = true` in Julia or
`common = TRUE` in R to estimate one variance shared by all responses.
Omitting `rho` retains the full source dependence. A fixed value reduces
the off-diagonal entries and preserves the source diagonal after the
small numerical adjustment used by this matrix route. Supply group labels
in matrix order in Julia. Continue to pass response names in their fitted
order when labelling the covariance report.

### [Fit a full phylogenetic response covariance](@id phylo-dep-matrix)

Use the tables and matrix from the [independent example](#phylo-indep-matrix).
The cluster covariance still comes from the supplied matrix. With
`phylo_dep()`, the model estimates a full covariance across the responses.
These wide and long fits use the same fixed kernel strength.

```r
wide_fit <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + shared(x) + phylo_dep(1 | cluster, Ainv = Q, rho = 0.55),
  wide, unit = "unit", cluster = "cluster"
)
long_fit <- gllvmTMB(
  value ~ 0 + response + x + phylo_dep(0 + response | cluster, vcv = V, rho = 0.55),
  long, unit = "unit", response = "response", cluster = "cluster"
)
response_covariance <- extract_Omega(long_fit, tiers = "phy", link_residual = "none")
```

```julia
wide_fit = gllvm(
    :(responses(a, b, c, d) ~ 1 + shared(x) + phylo_dep(1 | cluster, Ainv = Q, rho = 0.55)),
    wide; unit = :unit, kernel_env = (; Q), kernel_labels,
)
long_fit = gllvm(
    :(value ~ 0 + response + x + phylo_dep(0 + response | cluster, vcv = V, rho = 0.55)),
    long; unit = :unit, response = :response, kernel_env = (; V), kernel_labels,
)
response_covariance = extract_Omega(long_fit; tiers = ["phy"], link_residual = :none,
                                    response_names = ["a", "b", "c", "d"])
```

Read `response_covariance$Omega` in R or `response_covariance.Omega` in Julia.
For the supplied-matrix Gaussian formula, `A` also accepts the covariance.
Omit `rho` to use the full source dependence.

### [Fit phylogenetic intercepts from a tree](@id phylo-intercept-tree)

Use the wide and long response tables from the
[independent example](#phylo-indep-matrix). This
[Newick tree](assets/phylo-intercept-tree.newick) has an extra tip
called `unmeasured`. The fit retains that tip in the prior covariance.
Only measured response cells contribute to the likelihood.

```r
tree <- ape::read.tree("phylo-intercept-tree.newick")
wide_fit <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + shared(x) + phylo_dep(1 | cluster, tree = tree, rho = 0.55),
  wide, unit = "unit", cluster = "cluster"
)
long_fit <- gllvmTMB(
  value ~ 0 + response + x + phylo_dep(0 + response | cluster, tree = tree, rho = 0.55),
  long, unit = "unit", response = "response", cluster = "cluster"
)
tree_covariance <- extract_Omega(long_fit, tiers = "phy", link_residual = "none")
```

```julia
tree = strip(read("phylo-intercept-tree.newick", String))
wide_fit = gllvm(
    :(responses(a, b, c, d) ~ 1 + shared(x) + phylo_dep(1 | cluster, tree = tree, rho = 0.55)),
    wide; unit = :unit, kernel_env = (; tree),
)
long_fit = gllvm(
    :(value ~ 0 + response + x + phylo_dep(0 + response | cluster, tree = tree, rho = 0.55)),
    long; unit = :unit, response = :response, kernel_env = (; tree),
)
tree_covariance = extract_Omega(long_fit; tiers = ["phy"], link_residual = :none,
                                response_names = ["a", "b", "c", "d"])
```

All tips must be the same distance from the root, and the tip labels
must include every measured cluster. The tree supplies the labels,
so omit `kernel_labels` in Julia. The fitted tree covariance is on
the tip-correlation scale. Use `phylo_indep()` in the same positions
for separate response variances. With `common = true` in Julia or
`common = TRUE` in R, it estimates one shared variance.
If a tree and a matrix are both supplied, the shared-variance model
uses the matrix. The models with response-specific variances use the tree.

### [Fit related groups from a pedigree or matrix](@id animal-intercept-matrix)

Use the wide and long response tables and the labelled matrices
from the [supplied covariance example](#phylo-indep-matrix).
Here `cluster` identifies related individuals. Use `animal_indep()`
for separate response variances and `animal_dep()` for a full
response covariance. Both models can read a covariance `A`, an
inverse `Ainv`, or a pedigree with columns `id`, `sire` and `dam`.

```r
wide_fit <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + shared(x) + animal_dep(1 | cluster, Ainv = Q, rho = 0.55),
  wide, unit = "unit", cluster = "cluster"
)
long_fit <- gllvmTMB(
  value ~ 0 + response + x + animal_dep(0 + response | cluster, A = V, rho = 0.55),
  long, unit = "unit", response = "response", cluster = "cluster"
)
animal_covariance <- extract_Omega(long_fit, tiers = "phy", link_residual = "none")
```

```julia
wide_fit = gllvm(
    :(responses(a, b, c, d) ~ 1 + shared(x) + animal_dep(1 | cluster, Ainv = Q, rho = 0.55)),
    wide; unit = :unit, kernel_env = (; Q), kernel_labels,
)
long_fit = gllvm(
    :(value ~ 0 + response + x + animal_dep(0 + response | cluster, A = V, rho = 0.55)),
    long; unit = :unit, response = :response, kernel_env = (; V), kernel_labels,
)
animal_covariance = extract_Omega(long_fit; tiers = ["phy"], link_residual = :none,
                                  response_names = ["a", "b", "c", "d"])
```

Bind a pedigree with `pedigree = ped` inside the term and
`kernel_env = (; ped)` when calling Julia's fitter. Pedigree IDs
provide the kernel labels. When several inputs are supplied, the
fit uses the pedigree first, then `A`, then `Ainv`. Use
`common = true` in Julia or `common = TRUE` in R with
`animal_indep()` to share one variance across the responses.

Supply a dense covariance as `A`. The sparse source route follows R
and reads sparse `A` as a precision matrix, just like sparse `Ainv`.

### [Share one relationship variance across responses](@id relationship-intercept-aliases)

Use the response tables and tree from the
[tree example](#phylo-intercept-tree). An independent term gives each response
its own variance by default. Set `common = TRUE` in R or `common = true` in
Julia to estimate a single variance shared across all responses.

```r
shared_wide <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + shared(x) + phylo_indep(1 | cluster, tree = tree, common = TRUE),
  wide, unit = "unit", cluster = "cluster"
)
shared_long <- gllvmTMB(
  value ~ 0 + response + x + phylo_indep(0 + response | cluster, tree = tree, common = TRUE),
  long, unit = "unit", response = "response", cluster = "cluster"
)
```

```julia
shared_wide = gllvm(
    :(responses(a, b, c, d) ~ 1 + shared(x) + phylo_indep(1 | cluster, tree = tree, common = true)),
    wide; unit = :unit, kernel_env = (; tree),
)
shared_long = gllvm(
    :(value ~ 0 + response + x + phylo_indep(0 + response | cluster, tree = tree, common = true)),
    long; unit = :unit, response = :response, kernel_env = (; tree),
)
```

Use `animal_indep(..., common = true)` in Julia or
`animal_indep(..., common = TRUE)` in R with the supplied animal relationship
matrix. Older formulas can still use `phylo_scalar()` and `animal_scalar()`
for one shared variance, or `phylo_unique()` and `animal_unique()` for
separate variances. The legacy spellings emit a compatibility warning.
On the pinned R version, the standalone common-variance fit with omitted
`rho` reports its `phy` covariance tier as unavailable in `extract_Omega()`.
The paired fit check compares the stored variance and predictions independently.

### [Use the unified phylogenetic formula](@id unified-phylogenetic-formula)

Use the response tables and tree from the
[tree example](#phylo-intercept-tree). With `1 | cluster`, `phylo()`
fits one shared variance. The same formula term works in both layouts.

```r
unified_wide <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + shared(x) + phylo(1 | cluster, tree = tree),
  wide, unit = "unit", cluster = "cluster"
)
unified_long <- gllvmTMB(
  value ~ 0 + response + x + phylo(1 | cluster, tree = tree),
  long, unit = "unit", response = "response", cluster = "cluster"
)
```

```julia
unified_wide = gllvm(
    :(responses(a, b, c, d) ~ 1 + shared(x) + phylo(1 | cluster, tree = tree)),
    wide; unit = :unit, kernel_env = (; tree),
)
unified_long = gllvm(
    :(value ~ 0 + response + x + phylo(1 | cluster, tree = tree)),
    long; unit = :unit, response = :response, kernel_env = (; tree),
)
```

Use `phylo(0 + response | cluster, mode = "indep", tree = tree)` for
separate response variances in long data. The same form accepts `"dep"`
for full covariance or `"latent"` for a reduced-rank covariance. For the
latent mode, `d` sets the rank and `unique` adds a separate variance per
response. Supply the mode whenever the bar starts with `0 + response`.

### [Fit reduced-rank phylogenetic and animal covariance](@id relationship-latent-rank)

Use the response tables, matrix and tree from the
[supplied covariance](#phylo-indep-matrix) and [tree](#phylo-intercept-tree)
examples. The phylogenetic fits estimate two response axes on the tree.
The animal fits use one axis and a separate variance per response.

```r
phylo_wide <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + shared(x) + phylo_latent(cluster, d = 2, tree = tree, rho = 0.55),
  wide, unit = "unit", cluster = "cluster"
)
phylo_long <- gllvmTMB(
  value ~ 0 + response + x + phylo_latent(cluster, d = 2, tree = tree, rho = 0.55),
  long, unit = "unit", response = "response", cluster = "cluster"
)
animal_wide <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + shared(x) + animal_latent(cluster, A = V, unique = TRUE, rho = 0.55),
  wide, unit = "unit", cluster = "cluster"
)
animal_long <- gllvmTMB(
  value ~ 0 + response + x + animal_latent(cluster, A = V, unique = TRUE, rho = 0.55),
  long, unit = "unit", response = "response", cluster = "cluster"
)
response_covariance <- extract_Omega(phylo_long, tiers = "phy", link_residual = "none")
```

```julia
phylo_wide = gllvm(
    :(responses(a, b, c, d) ~ 1 + shared(x) + phylo_latent(cluster, d = 2, tree = tree, rho = 0.55)),
    wide; unit = :unit, kernel_env = (; tree),
)
phylo_long = gllvm(
    :(value ~ 0 + response + x + phylo_latent(cluster, d = 2, tree = tree, rho = 0.55)),
    long; unit = :unit, response = :response, kernel_env = (; tree),
)
animal_wide = gllvm(
    :(responses(a, b, c, d) ~ 1 + shared(x) + animal_latent(cluster, A = V, unique = true, rho = 0.55)),
    wide; unit = :unit, kernel_env = (; V), kernel_labels,
)
animal_long = gllvm(
    :(value ~ 0 + response + x + animal_latent(cluster, A = V, unique = true, rho = 0.55)),
    long; unit = :unit, response = :response, kernel_env = (; V), kernel_labels,
)
response_covariance = extract_Omega(phylo_long; tiers = ["phy"], link_residual = :none,
                                    response_names = ["a", "b", "c", "d"])
```

Both terms default to one axis. To pass a named rank in Julia, put the
whole number in `kernel_env`, for example `kernel_env = (; tree, rank = 2)`
with `d = rank` in the formula. For a pedigree, use `pedigree = ped`
in the animal term and bind `ped` in `kernel_env`. The fitted response
covariance is invariant to changes in loading orientation.
On this fixture, pinned R flags the animal fit at the boundary for a
response-specific standard deviation (`sd_phy_diag`). Check the fit
diagnostics before using the likelihood for model comparison.

### [Predict from a structured Gaussian fit](@id gaussian-source-prediction)

Continue with either the wide or the long fit from the
[tree example](#phylo-intercept-tree). Training predictions include the fitted
cluster effects. For new data, both fits take a long table with one row per
unit and response. A known cluster keeps its fitted effect. An unmeasured
cluster uses the fixed mean, including the tree tip named `unmeasured`.

```r
grid <- data.frame(unit = c(101, 102), cluster = c(as.character(long$cluster[1]), "unmeasured"),
                   response = c("a", "a"), x = rep(long$x[1], 2))
training <- fitted(long_fit)
wide_uncertainty <- predict(wide_fit, se.fit = TRUE)
long_uncertainty <- predict(long_fit, se.fit = TRUE)
known_and_new <- predict(wide_fit, newdata = grid)
fixed_only <- predict(long_fit, newdata = grid, re_form = ~0)
known_and_new
```

```julia
grid = (unit = [101, 102], cluster = [string(long.cluster[1]), "unmeasured"],
        response = ["a", "a"], x = fill(long.x[1], 2))
training = fitted(long_fit)
wide_uncertainty = predict(wide_fit; format = :table, se_fit = true)
long_uncertainty = predict(long_fit; format = :table, se_fit = true)
known_and_new = predict(wide_fit, grid; format = :table)
fixed_only = predict(long_fit, grid; re_form = :zero, format = :table)
known_and_new
```

R returns the input columns and an `est` column for fresh predictions.
Julia returns an estimate vector by default. Request `format = :table` for
labelled output. Use `re_form = ~0` in R or `re_form = :zero` in Julia to read
fixed means. The link and response means are identical for these fits.
On training rows, the standard error propagates the fitted fixed-effect
covariance with the estimated cluster effects held fixed. R names the
column `se.fit` and Julia names it `se_fit`. In Julia, `fitted(fit; se_fit = true)`
also returns the conditional training predictions and these standard errors.
For fresh rows, use point predictions.

### [Check residuals from a structured Gaussian fit](@id gaussian-source-residuals)

Use the wide and long fits from the [tree example](#phylo-intercept-tree).
The residuals use the fitted conditional mean and the observation SD.
In a Q–Q plot, systematic departures from the line can help identify
responses that the Gaussian observation model fits poorly.

```r
wide_residuals <- residuals(wide_fit, trait = c("b", "d"))
long_probabilities <- residuals(long_fit, trait = c("b", "d"), scale = "uniform")
qq <- predictive_check(long_fit, trait = c("b", "d"))
diagnostic_table(wide_residuals)
qq
```

```julia
wide_residuals = residuals(wide_fit; response = ["b", "d"])
long_probabilities = residuals(long_fit; response = ["b", "d"], scale = :uniform)
qq = predictive_check(long_fit; response = ["b", "d"])
diagnostic_table(wide_residuals)
qq
```

The `.row` column gives positions in the fitted training table, even
after selecting responses. The Gaussian CDF is continuous, so these
residuals draw no random numbers.

### [Simulate from a structured Gaussian fit](@id gaussian-source-simulation)

Continue with the wide and long fits from the [tree example](#phylo-intercept-tree).
Use `condition_on_RE` to keep the fitted source effects and redraw observation
noise. Each column represents one draw in training row order. The rank example
uses five draws so it can run quickly.

```r
wide_draws <- simulate(wide_fit, nsim = 5L, seed = 719L, condition_on_RE = TRUE)
long_ranks <- residuals(long_fit, type = "simulation_rank", nsim = 5L, seed = 719L,
                        trait = c("b", "d"), scale = "uniform")
diagnostic_table(long_ranks)
```

```julia
wide_draws = simulate(wide_fit; nsim = 5, seed = 719, condition_on_RE = true)
long_ranks = residuals(long_fit; type = :simulation_rank, nsim = 5, seed = 719,
                       response = ["b", "d"], scale = :uniform)
diagnostic_table(long_ranks)
```

With fresh long data, simulation uses its predicted means. Marginal training
draws redraw the source effects. Julia and R can assign seeded marginal
innovations to different covariance factors.

### [Inspect the fitted design of a structured Gaussian model](@id gaussian-source-design)

Use the same wide and long fits from the
[tree example](#phylo-intercept-tree). The measured frame and the
fixed-effect matrix follow the fitted row order. When a long input is
shuffled, both results follow that order. The count for residual degrees
of freedom subtracts the number of freely estimated coefficients and
covariance parameters from the measured response count.

```r
wide_design <- model.matrix(wide_fit)
long_frame <- model.frame(long_fit)
long_design <- model.matrix(long_fit)
c(wide_rows = nrow(wide_design), long_rows = nrow(long_frame),
  residual_df = df.residual(long_fit))
```

```julia
wide_design = modelmatrix(wide_fit)
long_frame = modelframe(long_fit)
long_design = modelmatrix(long_fit)
(wide_rows = size(wide_design, 1), long_rows = length(long_frame.value),
 residual_df = dof_residual(long_fit))
```

Julia returns the numeric matrix in the fitted coefficient order. The
measured frame returns named columns, using `value` and `response` for
a wide fit and the supplied measurement and label names for a long fit.
Use `modelframe(fit; format = :r_table)` for the legacy `trait` column
and `.y_wide_` measurement label on a wide fit.

### [Fit coefficients with a response kernel](@id fit-response-kernel-coefficients)

Here the rows and columns of `K` identify responses. Each response
has its own random intercept and slope. The fixed intercept and
slope are shared. Use a long table with one finite Gaussian
measurement per response and unit. Each unit carries one value of
`x`.

```r
library(gllvmTMB)
fit <- gllvmTMB(
  value ~ 1 + x + kernel_coef(1 + x | response, K = K, name = "env", rho = 0.58),
  data = long, unit = "unit", response = "response"
)
covariance <- extract_Sigma(fit, level = "column_coef")
```

```julia
using GLLVModels
fit = gllvm(
    :(value ~ 1 + x + kernel_coef(1 + x | response, K = K, name = "env", rho = 0.58)),
    long; unit = :unit, response = :response, kernel_env = (; K), kernel_labels,
)
covariance = extract_Sigma(fit; level = :column_coef)
```

`kernel_labels` lists the responses in the supplied matrix order.
Read `covariance.Sigma` in Julia or `covariance$Sigma` in R for the
covariance across the intercept and slope. The other covariance
factor is `K_rho`. Both fits keep the kernel diagonal and multiply
its off-diagonal entries by `rho`. Omit `rho` to estimate it.
Use `||` to fit a diagonal coefficient covariance.

Use `kernel_slope(x + z | response, K = K)` for slopes without a
random intercept. It uses the supplied kernel at full strength.
Read its predictor-basis covariance with `level = "column_slope"`
in R or `level = :column_slope` in Julia. The Julia formula route
covers long data with numeric basis predictors and one kernel term.
The [missing measurements example](#fit-response-coefficients-with-missing)
shows how to retain rows for fitted values.

### [Fit coefficients for related responses](@id fit-related-response-coefficients)

Use the same Gaussian long table as in the previous example.
`K` is a dense phylogenetic covariance and `A` is a dense animal
relationship covariance. Both matrices use the response labels
on their axes.

```r
fit_phylo <- gllvmTMB(
  value ~ 1 + x + phylo_coef(1 + x | response, vcv = K),
  data = long, unit = "unit", response = "response"
)
fit_animal <- gllvmTMB(
  value ~ 1 + x + animal_coef(1 + x | response, A = A),
  data = long, unit = "unit", response = "response"
)
phylo_covariance <- extract_Sigma(fit_phylo, level = "column_coef")
animal_covariance <- extract_Sigma(fit_animal, level = "column_coef")
```

```julia
fit_phylo = gllvm(
    :(value ~ 1 + x + phylo_coef(1 + x | response, vcv = K)),
    long; unit = :unit, response = :response, kernel_env = (; K), kernel_labels,
)
fit_animal = gllvm(
    :(value ~ 1 + x + animal_coef(1 + x | response, A = A)),
    long; unit = :unit, response = :response, kernel_env = (; A), kernel_labels,
)
phylo_covariance = extract_Sigma(fit_phylo; level = :column_coef)
animal_covariance = extract_Sigma(fit_animal; level = :column_coef)
```

The phylogenetic fit estimates `rho`. The animal fit defaults to
`rho = 1`. Set an explicit numeric `rho` between 0 and 1 in
either formula to fix the attenuation. The covariance of
the coefficients across responses has factors `K_rho` and
`Sigma`. The first factor keeps the supplied diagonal and
scales the off-diagonal entries. A slope-only dense relationship
fit at `rho = 1` adds `1e-8` to the supplied diagonal, as
in R's corresponding slope fit.

### [Fit response coefficients from a tree or pedigree](@id fit-response-coefficients-from-precision)

Use an ultrametric tree with labelled tips or a pedigree with one
row per individual and ID, sire and dam columns. Include ancestors
that have no measurements. The fit uses the marginal covariance
of the responses that occur in `long`.

```r
fit_tree <- gllvmTMB(
  value ~ 1 + x + phylo_coef(1 + x | response, tree = tree, rho = 0.58),
  data = long, unit = "unit", response = "response",
  control = gllvmTMBcontrol(se = TRUE)
)
fit_pedigree <- gllvmTMB(
  value ~ 1 + x + animal_coef(1 + x | response, pedigree = pedigree, rho = 0.58),
  data = long, unit = "unit", response = "response",
  control = gllvmTMBcontrol(se = TRUE)
)
tree_covariance <- extract_Sigma(fit_tree, level = "column_coef")
pedigree_covariance <- extract_Sigma(fit_pedigree, level = "column_coef")
fixed_covariance <- vcov(fit_tree)
fixed_correlation <- vcov(fit_tree, corr = TRUE)
```

```julia
fit_tree = gllvm(
    :(value ~ 1 + x + phylo_coef(1 + x | response, tree = tree, rho = 0.58)),
    long; unit = :unit, response = :response, kernel_env = (; tree), se = true,
)
fit_pedigree = gllvm(
    :(value ~ 1 + x + animal_coef(1 + x | response, pedigree = pedigree, rho = 0.58)),
    long; unit = :unit, response = :response, kernel_env = (; pedigree), se = true,
)
tree_covariance = extract_Sigma(fit_tree; level = :column_coef)
pedigree_covariance = extract_Sigma(fit_pedigree; level = :column_coef)
fixed_covariance = vcov(fit_tree)
fixed_correlation = vcov(fit_tree; corr = true)
```

In Julia, `tree` can be a Newick string. Use a table such as a
`DataFrame` or a named tuple of column vectors for `pedigree`.
For an animal precision matrix use `animal_coef(1 + x | response, Ainv = Q)`.
For phylogenetic coefficients, `vcv = Q` is a precision matrix
when `Q` is sparse. A dense `vcv` is a covariance matrix. Supply
matrix order through `kernel_labels`. At the slope-only endpoint
`rho = 1`, a dense `Ainv` adds the same diagonal adjustment as
dense `A`. Sparse precision, trees and pedigrees use the marginal
covariance at that endpoint.

`extract_Sigma` reports the covariance of the response-specific effects.
With standard errors enabled, `vcov` reports the covariance of the fixed
coefficients in the order given by `GLLVModels.coefnames(fit)` in Julia or
`names(coef(fit))`
in R. Set `corr = true` in Julia or `corr = TRUE` in R for its correlation
matrix.

### [Fit spatial response coefficients](@id fit-spatial-response-coefficients)

Here each response has one location and its own intercept and moisture
slope. Supply one row per response in `locations`, with columns
`response`, `east_km` and `north_km`. In the long measurement table,
`unit` identifies the measurement unit and `response` identifies
the location for its coefficients. The paired example uses the same
triangulation in both engines.

```r
column_mesh <- make_mesh(
  locations, c("east_km", "north_km"), mesh = triangulation, id_col = "response"
)
fit <- gllvmTMB(
  value ~ 1 + spatial_coef(1 + moisture | response, mesh = column_mesh),
  data = long, unit = "unit", response = "response"
)
covariance <- extract_Sigma(fit, level = "column_coef")
```

```julia
column_mesh = make_mesh(
    locations, ["east_km", "north_km"]; mesh = triangulation, id_col = "response",
)
fit = gllvm(
    :(value ~ 1 + spatial_coef(1 + moisture | response, mesh = column_mesh)),
    long; unit = :unit, response = :response, kernel_env = (; column_mesh),
)
covariance = extract_Sigma(fit; level = :column_coef)
```

In Julia, `triangulation` is the pair `(nodes, triangles)`. In R,
it is the mesh object from `fmesher`. Use the same mesh geometry
when comparing numerical estimates. `Sigma` is the covariance across
the coefficient basis and `K_rho` is the unit-diagonal correlation among
the response locations. The estimated practical range is
`covariance.source.practical_range` in Julia and
`covariance$source$practical_range` in R. Its units follow the coordinates.
The spatial coefficient model uses `rho = 1`.

### [Fit slopes for each response column](@id fit-response-column-slopes)

Put response intercepts in the fixed formula with `0 + response`.
The slope bar contains predictor names such as `x + z | response`.
Use `||` for a diagonal covariance across the predictors.
The examples use long Gaussian data. Supply `K` for phylogenetic
covariance and `A` for animal covariance, as in the related-response
example. The spatial fit uses the labelled `column_mesh` and long
measurements from the spatial example with predictors `moisture` and `z`.

```r
point_fit <- gllvmTMBcontrol(se = FALSE)
fit_iid <- gllvmTMB(
  y_slope ~ 0 + response + slope(x + z | response),
  data = long, unit = "unit", response = "response", control = point_fit
)
fit_phylo <- gllvmTMB(
  y_slope ~ 0 + response + phylo_slope(x + z | response, vcv = K),
  data = long, unit = "unit", response = "response", control = point_fit
)
fit_animal <- gllvmTMB(
  y_slope ~ 0 + response + animal_slope(x + z | response, A = A),
  data = long, unit = "unit", response = "response", control = point_fit
)
fit_spatial <- gllvmTMB(
  value ~ 0 + response + spatial_slope(moisture + z | response, mesh = column_mesh),
  data = spatial_long, unit = "unit", response = "response", control = point_fit
)
covariances <- lapply(list(fit_iid, fit_phylo, fit_animal, fit_spatial),
                      extract_Sigma, level = "column_slope")
```

```julia
fit_iid = gllvm(
    :(y_slope ~ 0 + response + slope(x + z | response)),
    long; unit = :unit, response = :response,
)
fit_phylo = gllvm(
    :(y_slope ~ 0 + response + phylo_slope(x + z | response, vcv = K)),
    long; unit = :unit, response = :response, kernel_env = (; K), kernel_labels,
)
fit_animal = gllvm(
    :(y_slope ~ 0 + response + animal_slope(x + z | response, A = A)),
    long; unit = :unit, response = :response, kernel_env = (; A), kernel_labels,
)
fit_spatial = gllvm(
    :(value ~ 0 + response + spatial_slope(moisture + z | response, mesh = column_mesh)),
    spatial_long; unit = :unit, response = :response, kernel_env = (; column_mesh),
)
covariances = map(fit -> extract_Sigma(fit; level = :column_slope),
                  (fit_iid, fit_phylo, fit_animal, fit_spatial))
```

Each result gives the slope covariance in `Sigma` and lists its
`predictors` and `column_labels`. The spatial result also gives
the fitted range in `source`. Use `phylo_slope` with a tree, or
`animal_slope` with a pedigree or inverse relationship matrix,
to use those input forms in the same workflow.

### [Display fitted models and variational objectives](@id display-fits-and-variational-objectives)

A fitted Gaussian response coefficient model displays its response and
unit counts, fixed effects and fitted likelihood. For the research
variational example, use a separate wide table called `binary` with
`unit` and four complete binary response columns. Use at least 100
units, one latent variable, and no additional response-specific variance.

```r
fit <- gllvmTMB(
  y_slope ~ 0 + response + slope(x + z | response),
  data = long, unit = "unit", response = "response", control = gllvmTMBcontrol(se = FALSE)
)
print(fit)
va <- gllvmTMB(
  responses(y1, y2, y3, y4) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  data = binary, unit = "unit", family = binomial(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
)
print(va)
estimates <- summary(va)$estimates
scores <- getLV(va, se = TRUE)
loadings <- extract_loadings(va)
```

```julia
using Distributions: Binomial

fit = gllvm(
    :(y_slope ~ 0 + response + slope(x + z | response)),
    long; unit = :unit, response = :response,
)
display(fit)
va = gllvm(
    :(responses(y1, y2, y3, y4) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    binary; unit = :unit, family = Binomial(), integration = :va,
)
display(va)
estimates = summary(va; format = :table).estimates
scores = getLV(va; se = true)
loadings = extract_loadings(va)
```

The variational section displays an evidence lower bound, or ELBO.
Read it from `va.elbo` in Julia. Both engines refuse log likelihood,
AIC and BIC for this variational result. Ordinary likelihood fitting
remains the default. For a complete Gaussian fit with one latent tier,
`print(fit; rule = :gllvmtmb_julia)` requests the quantities reported by
the Julia-bridge display in R. A single residual standard deviation is
unavailable through `sigma(fit)` in either package.

The two-column estimates table reports point estimates. The scores
are posterior means, and `scores.se` in Julia or `scores$se` in R
contains posterior SD conditional on the fitted point estimates.
These SDs do not give calibrated intervals. Both engines refuse
posterior SD output when the SD is constant across units.

Julia uses the original unit and response labels. Pass
`format = :r_matrix` to the Julia extractors to request R's positional
labels for this fit. Compare scores and loadings up to a common latent
axis sign. Prediction, fitted values and residuals are unavailable for
this variational fit.

### [Read coefficients and likelihood for the R Julia engine](@id bridge-coefficients-and-likelihood)

For the same wide Gaussian model with response intercepts, a single
latent tier and `unique = false`, start with the fitted model in
each language. The R fit uses `gllvmTMB(..., engine = "julia")`.
Read the intercepts and loadings together, then read the likelihood
and its parameter and observation counts.

```r
coefficients <- coef(fit)
likelihood <- logLik(fit)
df <- attr(likelihood, "df")
observations <- attr(likelihood, "nobs")
```

```julia
coefficients = coef(fit; format = :r_list)
likelihood = loglikelihood(fit; format = :report)
df = likelihood.df
observations = likelihood.nobs
```

The intercepts are in `coefficients.alpha` in Julia and
`coefficients$alpha` in R. Loadings follow the response order and use
the fitted latent rotation. Compare their implied response covariance
if a refit changes the signs of the axes.

For an ordinary wide Poisson log-link fit without offsets, weights
or latent predictors, supply the response labels and original
response-by-unit count matrix explicitly. The data enter only the
observation count in the likelihood report.

```julia
coefficients = coef(fit; format = :r_list, response_names = ["r3", "r1", "r4", "r2"])
likelihood = loglikelihood(fit; format = :report, y = Y)
```

Without a format keyword, Julia's calls return the coefficient
vector and the scalar log likelihood.

### [Read Wald intervals for the R Julia engine](@id bridge-wald-intervals)

Fit the same rank-one model with response-specific intercepts, one
loadings-only latent term, and `unique = false`. Here `gaussian_data`
and `count_data` each have the four response columns and one row per
unit. The two intercept sets are part of the fits. The Gaussian
Julia-engine interval report covers the observation residual SD and
loadings. The Poisson report also covers the fitted intercepts.

```r
form <- responses(r3, r1, r4, r2) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)
gaussian_fit <- gllvmTMB(form, gaussian_data, unit = "unit",
                        family = gaussian(), engine = "julia")
count_fit <- gllvmTMB(form, count_data, unit = "unit",
                     family = poisson(), engine = "julia")

gaussian_ci <- confint(gaussian_fit, method = "wald")
count_ci <- confint(count_fit, method = "wald", level = 0.90,
                   parm = c("Lambda[4,1]", "beta[1]", "Lambda[4,1]"))
```

```julia
form = :(responses(r3, r1, r4, r2) ~ 1 + latent(1 | unit, d = 1, unique = false))
gaussian_fit = gllvm(form, gaussian_data; unit = :unit)
count_fit = gllvm(form, count_data; unit = :unit, family = GLLVModels.Poisson())
Y = permutedims(hcat(count_data.r3, count_data.r1, count_data.r4, count_data.r2))

gaussian_ci = confint(gaussian_fit; rule = :gllvmtmb_julia, method = :wald)
count_ci = confint(count_fit, Y; rule = :gllvmtmb_julia, method = :wald, level = 0.90,
                   parm = ["Lambda[4,1]", "beta[1]", "Lambda[4,1]"])
```

For long data, use the same response order in R and Julia before
selecting any coordinate by index. The Julia long formula sorts
response labels. In this example the fourth response in the long
formula is `r4`, while the fourth response in the wide formula above
is `r2`. Keep the fitted response grid for the Gaussian interval report.

```r
response_names_long <- sort(c("r3", "r1", "r4", "r2"))
to_long <- function(data) {
  values <- stack(data[response_names_long])
  data.frame(unit = rep(data$unit, times = length(response_names_long)),
             response = values$ind, value = values$values)
}
long_formula <- value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE)
gaussian_long <- gllvmTMB(long_formula, to_long(gaussian_data), unit = "unit",
                         response = "response", family = gaussian(), engine = "julia")
count_long <- gllvmTMB(long_formula, to_long(count_data), unit = "unit",
                      response = "response", family = poisson(), engine = "julia")
gaussian_ci_long <- confint(gaussian_long, method = "wald")
count_ci_long <- confint(count_long, method = "wald", level = 0.90,
                        parm = c("Lambda[4,1]", "beta[1]", "Lambda[4,1]"))
```

```julia
response_names_long = sort(["r3", "r1", "r4", "r2"])
function to_long(data, responses)
    return (
        unit = repeat(data.unit, length(responses)),
        response = repeat(responses; inner = length(data.unit)),
        value = vcat((getproperty(data, Symbol(label)) for label in responses)...),
    )
end
gaussian_long = gllvm(@formula(value ~ 1), to_long(gaussian_data, response_names_long);
                      K = 1, unit = :unit, response = :response, keep_data = true)
count_grid = to_long(count_data, response_names_long)
count_long = gllvm(@formula(value ~ 1), count_grid; K = 1, unit = :unit, response = :response,
                   family = GLLVModels.Poisson())
counts = Dict(zip(zip(count_grid.unit, count_grid.response), count_grid.value))
Y_long = [counts[(id, label)] for label in response_names_long, id in sort(unique(count_grid.unit))]

gaussian_ci_long = confint(gaussian_long; rule = :gllvmtmb_julia, method = :wald)
count_ci_long = confint(count_long, Y_long; rule = :gllvmtmb_julia, method = :wald, level = 0.90,
                        parm = ["Lambda[4,1]", "beta[1]", "Lambda[4,1]"])
```

With masked Julia Poisson data, pass the same response-by-unit mask used
to fit the model. The R Julia engine uses a stored interval report if
one was computed at fit time. Otherwise it refits with Wald. Julia's
explicit rule reads Wald bounds from the current fit. On these routes
`method = :stored` reports that no bridge bounds were saved. A request
for R's stored bounds at another level requires an explicit recomputation.

### [Summarize fits from the R Julia engine](@id bridge-summary)

Use the same `gaussian_fit` and `count_fit` as in the Wald example.
For Poisson, pass the training matrix `Y` and the response names in
formula order in Julia. For masked training data, supply the fitted
mask or use the original measurements with `missing` cells.

```r
gaussian_report <- summary(gaussian_fit)
count_report <- summary(count_fit)
print(count_report, digits = 2)
fixed <- tidy(count_fit, effects = "fixed")
latent_sd <- tidy(count_fit, effects = "ran_pars")
```

```julia
response_names = ["r3", "r1", "r4", "r2"]
gaussian_report = summary(gaussian_fit; rule = :gllvmtmb_julia)
count_report = summary(count_fit, Y; rule = :gllvmtmb_julia, response_names)
show(stdout, count_report; digits = 2)
fixed = tidy(count_fit; rule = :gllvmtmb_julia, effects = :fixed, response_names)
latent_sd = tidy(count_fit; rule = :gllvmtmb_julia, effects = :ran_pars, response_names)
```

The report includes fitted means, loadings, covariance and the measured
cell count used for BIC. The Gaussian covariance includes its observation
residual variance. The Poisson covariance and correlation are on the
link scale. The latent SDs in `tidy` use the shared loadings alone.
The fixed table keeps R's `trait` term prefix for this bridge view.
Use [the Wald report](#bridge-wald-intervals) for uncertainty.

### [Read training predictions for the R Julia engine](@id bridge-training-prediction)

Use the same complete wide Gaussian fit as in the coefficient example.
The R Julia engine defaults to link-scale predictions and response-scale
fitted values. Request the scale explicitly in Julia when matching an R call.

```r
predictions <- predict(fit, type = "link")
means <- fitted(fit)
errors <- residuals(fit, type = "response")
```

```julia
predictions = predict(fit; type = :link, format = :r_table)
means = fitted(fit; format = :r_matrix)
errors = residuals(fit; rule = :gllvmtmb_julia, type = :response)
```

The explicit R table uses the historical columns `trait`, `unit`,
and `est`. Here `trait` names the modeled response. Response varies
fastest within each unit. The fitted matrix labels its response rows
and unit columns. Compare by both labels if R and Julia use different
fitted unit orders. These R views use the training units and their
conditional latent scores.

For the checked Poisson fit, pass the original response-by-unit count
matrix as `y`, and pass the training mask if the fit used one.
Supply the labels explicitly when the fit was made from a matrix.

```julia
predictions = predict(fit; y = Y, type = :link, format = :r_table,
                      response_names = responses, unit_names = units)
means = fitted(fit; y = Y, format = :r_matrix,
               response_names = responses, unit_names = units)
errors = residuals(fit; y = Y, rule = :gllvmtmb_julia, type = :pearson)
```

For the explicit residual rule, `type = :response` subtracts the fitted
mean on the response scale. `type = :pearson` also divides by the fitted
conditional SD. Unmeasured cells occupy their original positions and
return Julia `missing`, corresponding to R `NA`. Native Julia calls
still return their existing matrix and residual defaults.

### [Inspect the fitted training design](@id bridge-training-design)

Use the [complete Gaussian data](assets/ridge-path-gaussian.csv) with one
latent axis and one intercept per response. The pinned R Julia engine
returns fitted means and residuals from the wide fit. Its returned object
omits the formula and the data required by `model.frame()`,
`model.matrix()`, and `terms()`. The native R long fit supplies the
training design.

```r
library(gllvmTMB)

wide <- read.csv("ridge-path-gaussian.csv")
wide_fit <- gllvmTMB(
  responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  wide, unit = "unit", engine = "julia"
)
for (accessor in list(model.frame, model.matrix, terms)) {
  err <- tryCatch(accessor(wide_fit), error = identity)
  stopifnot(inherits(err, "gllvmTMB_training_frame_unavailable"))
}

long <- data.frame(
  unit = rep(wide$unit, each = 3),
  response = rep(c("a", "b", "c"), nrow(wide)),
  value = as.vector(t(wide[c("a", "b", "c")]))
)
long_formula <- value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE)
long_bridge <- gllvmTMB(
  long_formula, long, unit = "unit", response = "response", engine = "julia"
)
for (accessor in list(model.frame, model.matrix, terms)) {
  err <- tryCatch(accessor(long_bridge), error = identity)
  stopifnot(inherits(err, "gllvmTMB_training_frame_unavailable"))
}
long_fit <- gllvmTMB(
  long_formula, long, unit = "unit", response = "response", engine = "tmb"
)
stopifnot(nrow(model.frame(long_fit)) == nobs(long_fit))
stopifnot(abs(as.numeric(logLik(wide_fit) - logLik(long_fit))) < 1e-5)
print(dim(model.matrix(long_fit)))
```

Ordinary Julia functions read the wide training design. For a long
Julia formula, pass `keep_data = true` to retain it. Pass
`rule = :gllvmtmb_julia` to reproduce the pinned bridge refusal on a
checked Gaussian, Poisson, binomial, NB1, NB2, Beta, Gamma, ordinal or
complete mixed Gaussian, Poisson and binomial fit. The checked binomial
links are logit, probit and complementary log-log, and the ordinal links
are logit and probit. The checked R Gamma fits use the bridge's
documented opt-in.

Use the default Julia accessors when a fit keeps its training data.
For example, a retained grouped-binomial fit supplies its measured
counts, trial totals and fixed-effect design. The explicit bridge rule
also applies when the Julia result retains those data.

```julia
using GLLVModels, DelimitedFiles

raw, _ = readdlm("ridge-path-gaussian.csv", ',', Float64; header = true)
wide = (; unit = Int.(raw[:, 1]), a = raw[:, 2], b = raw[:, 3], c = raw[:, 4])
wide_fit = gllvm(
    :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    wide; unit = :unit,
)
for accessor in (modelframe, modelmatrix, terms)
    err = try
        accessor(wide_fit; rule = :gllvmtmb_julia)
    catch e
        e
    end
    @assert err isa ArgumentError && occursin("stores no formula or training data", err.msg)
end

long = (; unit = repeat(wide.unit; inner = 3),
         response = repeat(["a", "b", "c"], length(wide.unit)),
         value = vec(permutedims(hcat(wide.a, wide.b, wide.c))))
long_fit = gllvm(@formula(value ~ 1), long;
                 unit = :unit, response = :response, K = 1, keep_data = true)
@assert length(modelframe(long_fit).value) == nobs(long_fit)
@assert isapprox(loglikelihood(wide_fit), loglikelihood(long_fit); atol = 1e-5, rtol = 0)
@assert modelmatrix(wide_fit) == modelmatrix(long_fit)
for accessor in (modelframe, modelmatrix, terms)
    err = try
        accessor(long_fit; rule = :gllvmtmb_julia)
    catch e
        e
    end
    @assert err isa ArgumentError && occursin("stores no formula or training data", err.msg)
end
println(size(modelmatrix(long_fit)))
```

### [Check whether a fitted score is centered](@id paired-gaussian-consistency)

Use the [complete Gaussian data](assets/ridge-path-gaussian.csv) with
one measurement per unit and response. Both formulas fit one unit
latent axis and separate response intercepts.

```r
library(gllvmTMB)

wide <- read.csv("ridge-path-gaussian.csv")
long <- data.frame(
  unit = rep(wide$unit, each = 3),
  response = rep(c("a", "b", "c"), nrow(wide)),
  value = as.vector(t(wide[c("a", "b", "c")]))
)
wide_fit <- gllvmTMB(
  responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  wide, unit = "unit"
)
long_fit <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
  long, unit = "unit", response = "response"
)
for (fit in list(wide_fit, long_fit)) {
  refusal <- tryCatch(
    gllvmTMB_check_consistency(fit, n_sim = 12L, seed = 420L),
    gllvmTMB_check_consistency_simulation_unavailable = conditionMessage
  )
  print(refusal)
}
```

```julia
using DelimitedFiles, GLLVModels

raw, _ = readdlm("ridge-path-gaussian.csv", ',', Float64; header = true)
wide = (; unit = Int.(raw[:, 1]), a = raw[:, 2], b = raw[:, 3], c = raw[:, 4])
long = (; unit = repeat(wide.unit; inner = 3),
         response = repeat(["a", "b", "c"], length(wide.unit)),
         value = vec(permutedims(hcat(wide.a, wide.b, wide.c))))
wide_fit = gllvm(
    :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    wide; unit = :unit,
)
long_fit = gllvm(@formula(value ~ 1), long;
                 unit = :unit, response = :response, K = 1, keep_data = true)
for fit in (wide_fit, long_fit)
    refusal = try
        gllvmTMB_check_consistency(fit; n_sim = 12, seed = 420, rule = :gllvmtmb)
    catch err
        err isa ArgumentError || rethrow()
        err.msg
    end
    println(refusal)
    println(gllvmTMB_check_consistency(fit; n_sim = 12, seed = 420, format = :text))
end
```

Pinned R reports that its internal template cannot simulate for this
check. The explicit Julia rule reproduces that refusal. The native
Julia check simulates at the fitted Gaussian parameters and reports
the marginal score test. Omit `format = :text` to access the raw score
matrix. Julia's parameter flags use standardized mean scores. The
12-replicate example is an interface check.

### [Simulate training responses for the R Julia engine](@id bridge-gaussian-simulation)

Use the wide Gaussian fit from the training prediction example.
These simulations condition on the fitted scores and draw new
Gaussian observation errors. The R Julia engine draws one response
at a time and then stacks cells with response varying fastest.

```r
simulations <- simulate(fit, nsim = 3L, seed = 104L)
ranks <- residuals(fit, type = "simulation_rank", nsim = 3L, seed = 104L)
```

```julia
simulations = simulate(fit; rule = :gllvmtmb_julia, nsim = 3, seed = 104)
ranks = diagnostic_table(residuals(
    fit; rule = :gllvmtmb_julia, type = :simulation_rank, nsim = 3, seed = 104,
))
```

The named simulation matrix keeps one column per draw and one row per
response-unit cell. It keeps unmeasured positions as Julia `missing`,
corresponding to R `NA`. The rank residual table keeps measured rows
in input cell order and uses the separate `seed + 1` stream for ranks.
Use `scale = :uniform` in Julia or `scale = "uniform"` in R for the
rank probabilities. Select a response after the seeded ranks have
been calculated to keep those ranks reproducible.

With its ordinary defaults, Julia's wide Gaussian `simulate(fit)`
draws new latent scores and returns a response-by-unit-by-draw array.
The R rule uses the retained training units and conditions on their
fitted scores.

### [Simulate training counts for the R Julia engine](@id bridge-poisson-simulation)

Use the one-axis wide Poisson fit from the training prediction example.
In Julia, `Y` is the original response-by-unit matrix, `response_labels`
lists its rows, and `units` lists its columns. Align the units to R's
fitted column order when comparing seeded draws.

```r
simulations <- simulate(fit, nsim = 3L, seed = 104L)
ranks <- residuals(fit, type = "simulation_rank", nsim = 3L, seed = 104L)
```

```julia
simulations = simulate(
    fit; y = Y, rule = :gllvmtmb_julia, nsim = 3, seed = 104,
    response_names = response_labels, unit_names = units,
)
ranks = diagnostic_table(residuals(
    fit; y = Y, rule = :gllvmtmb_julia, type = :simulation_rank, nsim = 3, seed = 104,
    response_names = response_labels, unit_names = units,
))
```

For a masked Julia fit, pass its original `mask` to both calls.
The simulation matrix retains each unmeasured position as Julia `missing`,
corresponding to R `NA`. The rank table contains measured cells only.
The draw uses each training cell's conditional Poisson rate, holding the
fitted latent scores fixed. The rank probabilities use a separate
`seed + 1` stream. Use `scale = :uniform` in Julia or `scale = "uniform"`
in R for those probabilities. The R Julia-engine rule accepts training
rows with `condition_on_RE = true`.

The positional Julia call `simulate(fit, n)` still uses the native
simulation behavior.

### [Simulate training successes for the R Julia engine](@id bridge-binomial-simulation)

Fit a complete wide binomial table with `responses(...)`. For grouped
trials, write `cbind(successes, failures)` on the left. Name a
single-trial column with `response_label = column`. In Julia,
`Y` contains the original success counts and `N` contains the
successes plus failures, with responses in rows and units in columns.
Use `N = nothing` when each cell has one trial. Pass the labels in that
same order, matching R's fitted unit order for a seeded comparison.

```r
simulations <- simulate(fit, nsim = 3L, seed = 104L)
ranks <- residuals(fit, type = "simulation_rank", nsim = 3L, seed = 104L)
```

```julia
simulations = simulate(
    fit; y = Y, N = N, rule = :gllvmtmb_julia, nsim = 3, seed = 104,
    response_names = response_labels, unit_names = units,
)
ranks = diagnostic_table(residuals(
    fit; y = Y, N = N, rule = :gllvmtmb_julia, type = :simulation_rank, nsim = 3, seed = 104,
    response_names = response_labels, unit_names = units,
))
```

The simulations draw successful counts at the conditional fitted
probabilities. The rank table also uses success counts. An explicit
seed uses the R 4.5.3 stream. The simulated matrix has one row per
response-unit cell and one column per draw. Julia's positional
`simulate(fit, n; N)` and `residuals(fit, Y; N)` keep their
existing defaults.

#### Keep missing and zero-trial cells

Fit the wide table in R with `missing = miss_control(response = "include")`.
For the ordinary Julia wide Binomial fit, retain the original response
grid. Set `observed` to the Boolean matrix used during fitting. In the
example below, Julia stores zeros for missing or zero-trial pairs in
both `Y` and `N`. The R calls use the companion R candidate's trial
reader. The older pinned R reader reports an error for these
post-fit calls.

```r
simulations <- simulate(fit, nsim = 3L, seed = 104L)
ranks <- residuals(fit, type = "simulation_rank", nsim = 3L, seed = 104L)
```

```julia
simulations = simulate(
    fit; y = Y, N = N, mask = observed, rule = :gllvmtmb_julia,
    nsim = 3, seed = 104, response_names = response_labels, unit_names = units,
)
ranks = diagnostic_table(residuals(
    fit; y = Y, N = N, mask = observed, rule = :gllvmtmb_julia,
    type = :simulation_rank, nsim = 3, seed = 104,
    response_names = response_labels, unit_names = units,
))
```

Simulations retain the original cell positions, with R `NA` or Julia
`missing` at masked cells. The rank table keeps measured cells and
their original row numbers. A masked cell with a missing or zero
trial total consumes no random draw. A known positive trial total
keeps its position in the seeded stream.

### [Simulate negative-binomial training counts](@id bridge-negative-binomial-simulation)

This example uses four count columns on the fitted units. With
`nbinom1()`, each response has linear overdispersion `phi` and
conditional variance `mu * (1 + phi)`. With `nbinom2()`, each response
has size `r` and conditional variance `mu + mu^2 / r`. Use the same family
in both calls. The examples below use NB1.

```r
fit <- gllvmTMB(
  responses(r1, r2, r3, r4) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  data = counts, unit = "unit", family = nbinom1(), engine = "julia",
  missing = miss_control(response = "include")
)
means <- fitted(fit)
link <- predict(fit, type = "link")
simulations <- simulate(fit, nsim = 3L, seed = 104L)
pearson <- residuals(fit, type = "pearson")
ranks <- residuals(fit, type = "simulation_rank", nsim = 3L, seed = 104L)
```

```julia
fit = gllvm(
    :(responses(r1, r2, r3, r4) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    counts; unit = :unit, family = nbinom1(),
    missing = miss_control(response = "include"),
)
means = fitted(fit; y = Y, format = :r_matrix,
               response_names = response_labels, unit_names = units)
link = predict(fit; y = Y, type = :link, format = :r_table,
               response_names = response_labels, unit_names = units)
simulations = simulate(
    fit; y = Y, rule = :gllvmtmb_julia, nsim = 3, seed = 104,
    response_names = response_labels, unit_names = units,
)
pearson = residuals(
    fit; y = Y, rule = :gllvmtmb_julia, type = :pearson,
    response_names = response_labels, unit_names = units,
)
ranks = diagnostic_table(residuals(
    fit; y = Y, rule = :gllvmtmb_julia, type = :simulation_rank, nsim = 3, seed = 104,
    response_names = response_labels, unit_names = units,
))
```

In Julia, `Y` is the original response-by-unit matrix and
`response_labels` and `units` name its two axes. Match the fitted unit
order when comparing seeded draws. For a matrix with zero placeholders
for missing values, supply the original Boolean `mask` to the
post-fit calls. Simulation keeps the unmeasured positions as Julia
`missing` or R `NA`. The rank table uses measured counts and retains
their original cell indices. Use `type = :response` in Julia or
`type = "response"` in R for the unstandardized residuals. The
checked explicit rule conditions on the training latent scores.

### [Simulate Gamma training responses](@id bridge-gamma-simulation)

Use a log-linked Gamma model for positive measurements. This example fits one
Gamma shape per response. In Julia, set `disp_group = :response` to request those
separate shapes. Omitting the option keeps the existing shared-shape default.
The pinned R version requires the option shown below to admit this model through
`engine = "julia"`. Its warning says the fit uses a shared shape. On this model,
the fitted bridge result contains four different shapes.

```r
# The pinned R version requires this option for Gamma with engine = "julia".
gamma_option <- options(gllvmTMB.julia_gamma_shared_shape = TRUE)
fit <- gllvmTMB(
  responses(r1, r2, r3, r4) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  data = measurements, unit = "unit", family = Gamma(link = "log"), engine = "julia",
  missing = miss_control(response = "include")
)
options(gamma_option)
means <- fitted(fit)
link <- predict(fit, type = "link")
simulations <- simulate(fit, nsim = 3L, seed = 104L)
pearson <- residuals(fit, type = "pearson")
ranks <- residuals(fit, type = "simulation_rank", nsim = 3L, seed = 104L)
```

```julia
using Distributions: Gamma

fit = gllvm(
    :(responses(r1, r2, r3, r4) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    measurements; unit = :unit, family = Gamma(), disp_group = :response,
    missing = miss_control(response = "include"),
)
means = fitted(fit; y = Y, format = :r_matrix,
               response_names = response_labels, unit_names = units)
link = predict(fit; y = Y, type = :link, format = :r_table,
               response_names = response_labels, unit_names = units)
simulations = simulate(
    fit; y = Y, rule = :gllvmtmb_julia, nsim = 3, seed = 104,
    response_names = response_labels, unit_names = units,
)
pearson = residuals(
    fit; y = Y, rule = :gllvmtmb_julia, type = :pearson,
    response_names = response_labels, unit_names = units,
)
ranks = diagnostic_table(residuals(
    fit; y = Y, rule = :gllvmtmb_julia, type = :simulation_rank, nsim = 3, seed = 104,
    response_names = response_labels, unit_names = units,
))
```

In Julia, `Y` contains the original measurements, with one row per response and
one column per unit. Supply the fitted mask if you pass a matrix with placeholders
for missing measurements. The simulation uses the conditional mean and the fitted
shape of each response. Pearson residuals divide by the corresponding conditional
standard deviation, `mu / sqrt(shape)`. Simulations keep the original cell
positions and mark unmeasured cells as missing. The rank table reports measured
cells with their original row numbers.

### [Simulate Beta training responses](@id bridge-beta-simulation)

Use Beta for continuous proportions strictly between zero and one.
The wide fit estimates a separate precision for each response and uses a
logit link. In this example `measurements` has one row per unit and four
response columns.

```r
fit <- gllvmTMB(
  responses(r1, r2, r3, r4) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  data = measurements, unit = "unit", family = Beta(), engine = "julia",
  missing = miss_control(response = "include")
)
means <- fitted(fit)
link <- predict(fit, type = "link")
simulations <- simulate(fit, nsim = 3L, seed = 104L)
pearson <- residuals(fit, type = "pearson")
ranks <- residuals(fit, type = "simulation_rank", nsim = 3L, seed = 104L)
covariance <- extract_residual_cov(fit)
correlation <- extract_residual_cor(fit)
```

```julia
using Distributions: Beta

fit = gllvm(
    :(responses(r1, r2, r3, r4) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    measurements; unit = :unit, family = Beta(),
    missing = miss_control(response = "include"),
)
means = fitted(fit; y = Y, format = :r_matrix,
               response_names = response_labels, unit_names = units)
link = predict(fit; y = Y, type = :link, format = :r_table,
               response_names = response_labels, unit_names = units)
simulations = simulate(
    fit; y = Y, rule = :gllvmtmb_julia, nsim = 3, seed = 104,
    response_names = response_labels, unit_names = units,
)
pearson = residuals(
    fit; y = Y, rule = :gllvmtmb_julia, type = :pearson,
    response_names = response_labels, unit_names = units,
)
ranks = diagnostic_table(residuals(
    fit; y = Y, rule = :gllvmtmb_julia, type = :simulation_rank, nsim = 3, seed = 104,
    response_names = response_labels, unit_names = units,
))
covariance = extract_residual_cov(fit; y = Y, format = :r_matrix,
                                  response_names = response_labels)
correlation = extract_residual_cor(fit; y = Y, format = :r_matrix,
                                  response_names = response_labels)
```

In Julia, pass the original response-by-unit matrix as `Y`. If it contains
placeholders for missing measurements, also pass the fitted Boolean `mask`.
The conditional Beta draws use the fitted mean and the precision of each
response. Simulations keep the unmeasured positions as missing, and the rank
table keeps the measured cells and their original indices. The covariance
report adds the fitted Beta link-residual diagonal to the loading covariance.
The correlation uses that same total covariance.

### [Compare a fitted covariance to a reference matrix](@id bridge-covariance-table)

Download the [Gaussian response table](assets/gaussian-unit-effect-sd.csv).
The wide and long formulas fit the same unit covariance, with one shared
loading axis and an independent variance for each response. The reference
matrix deliberately lists responses in reverse order.

```r
library(gllvmTMB)

wide <- read.csv("gaussian-unit-effect-sd.csv")
labels <- c("a", "b", "c", "d")
long <- do.call(rbind, lapply(labels, function(name) {
  data.frame(unit = wide$id, response = name, value = wide[[name]])
}))
wide_fit <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = TRUE),
  wide, unit = "id"
)
long_fit <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = TRUE),
  long, unit = "unit", response = "response"
)
truth_names <- rev(labels)
truth <- matrix(c(5, 0.7, -0.3, 0.2,
                  0.7, 4, 0.5, -0.1,
                  -0.3, 0.5, 3, 0.4,
                  0.2, -0.1, 0.4, 2), nrow = 4, byrow = TRUE,
                dimnames = list(truth_names, truth_names))
wide_rows <- extract_Sigma_table(wide_fit, entries = "offdiag")
long_rows <- extract_Sigma_table(long_fit, entries = "offdiag")
wide_comparison <- compare_Sigma_table(wide_rows, truth)
long_comparison <- compare_Sigma_table(long_rows, truth)
```

```julia
using DelimitedFiles, GLLVModels, Statistics

values, _ = readdlm("gaussian-unit-effect-sd.csv", ',', Float64; header = true)
wide = (id = Int.(values[:, 1]), a = values[:, 2], b = values[:, 3],
        c = values[:, 4], d = values[:, 5])
labels = ["a", "b", "c", "d"]
long = (unit = repeat(wide.id, 4),
        response = repeat(labels; inner = length(wide.id)),
        value = vcat(wide.a, wide.b, wide.c, wide.d))
wide_fit = gllvm(
    :(responses(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = true)),
    wide; unit = :id,
)
fixed_residual_sd = max(1e-3 * std(long.value), 1e-6)
long_fit = gllvm(@formula(value ~ 1), long;
                 unit = :unit, response = :response, K = 1,
                 pervar = true, fixed_residual_sd, keep_data = true)
truth_names = reverse(labels)
truth = [5.0 0.7 -0.3 0.2
         0.7 4.0 0.5 -0.1
         -0.3 0.5 3.0 0.4
         0.2 -0.1 0.4 2.0]
wide_rows = extract_Sigma_table(wide_fit; entries = :offdiag)
long_rows = extract_Sigma_table(long_fit; entries = :offdiag)
wide_comparison = compare_Sigma_table(wide_rows, truth; truth_names)
long_comparison = compare_Sigma_table(long_rows, truth; truth_names)
```

The comparison matches the reference by response name. Each row reports
the fitted entry, the reference value, and their signed and absolute
differences. Pass the correlation measure to both calls to compare
correlations. Use `part = :unique` on the extractor to read the fitted
diagonal component. The long Julia fit retains the labels with
`keep_data = true` and fixes the small observation SD to R's convention.

For the [grouped Beta fit](#bridge-beta-simulation), supply the original
training matrix as `y` and the labels as `response_names` in Julia. The total
covariance includes the Beta link-residual diagonal. Pass
`link_residual = :none` to read the loading covariance alone.

### Read a fitted correlation table

Download the [Gaussian response table](assets/structured-rank-gaussian.csv).
The wide and long formulas below fit the same two-factor model. The
correlation table reads the implied loading covariance, so the signs or
rotation of the individual factors do not affect it. Julia retains the
matrix view, and `format = :r_table` requests the named rows.

```r
library(gllvmTMB)

wide <- read.csv("structured-rank-gaussian.csv")
wide$unit <- seq_len(nrow(wide))
long <- do.call(rbind, lapply(c("t1", "t2", "t3", "t4"), function(nm) {
  data.frame(unit = wide$unit, response = nm, value = wide[[nm]])
}))
fit_control <- gllvmTMBcontrol(
  optimizer = "optim", optArgs = list(method = "BFGS", control = list(reltol = 1e-13))
)
wide_fit <- gllvmTMB(
  responses(t1, t2, t3, t4) ~ 1 + latent(1 | unit, d = 2, unique = FALSE),
  wide, unit = "unit", control = fit_control
)
long_fit <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE),
  long, unit = "unit", response = "response", control = fit_control
)
wide_cor <- extract_correlations(wide_fit)
long_cor <- extract_correlations(long_fit, pair = c("t4", "t1"),
                                 method = "fisher-z", level = 0.90)
```

```julia
using DelimitedFiles, GLLVModels

raw, _ = readdlm("structured-rank-gaussian.csv", ',', Float64; header = true)
unit = collect(axes(raw, 1))
t1, t2, t3, t4 = [raw[:, j] for j in 1:4]
wide = (; unit, t1, t2, t3, t4)
long = (; unit = repeat(unit, 4),
          response = repeat(["t1", "t2", "t3", "t4"]; inner = length(unit)),
          value = vcat(t1, t2, t3, t4))
wide_fit = gllvm(
    :(responses(t1, t2, t3, t4) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    wide; unit = :unit,
)
grouping = [GroupingTerm(:unit; mode = :latent, rank = 2, unique = false)]
long_fit = gllvm(@formula(value ~ 1), long; grouping, unit = :unit,
                 response = :response)
wide_cor = extract_correlations(wide_fit; format = :r_table)
long_cor = extract_correlations(long_fit; format = :r_table, pair = ("t4", "t1"),
                                response_names = ["t1", "t2", "t3", "t4"],
                                method = "fisher-z", level = 0.90)
```

The default table lists each response pair once. Use `entries = :offdiag`
to list both directions or `entries = :all` to also include the diagonal.
Use `tier = :unit` or `tier = :unit_obs` to select one fitted tier.
Fisher-z intervals are heuristic. Use `n_eff` to supply a defensible
effective sample size. For a grouped Gaussian fit, the automatic count
comes from the fitted grouping levels of the selected tier.

### [Print fitted covariance and correlation tables](@id paired-reportable-covariance)

Use the [same Gaussian observations](assets/ridge-path-gaussian.csv)
in wide and long form. The fitted covariance report lists the response
pair, component, estimate and interval status. The displayed columns
hide internal validation metadata while the rows remain available for
programmatic checks.

```r
library(gllvmTMB)

wide <- read.csv("ridge-path-gaussian.csv")
long <- data.frame(
  unit = rep(wide$unit, each = 3),
  response = rep(c("a", "b", "c"), nrow(wide)),
  value = as.vector(t(wide[c("a", "b", "c")]))
)
wide_fit <- gllvmTMB(
  responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  wide, unit = "unit"
)
long_fit <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
  long, unit = "unit", response = "response"
)
wide_rows <- extract_Sigma_table(wide_fit, entries = "offdiag")
long_rows <- extract_Sigma_table(long_fit, measure = "correlation", entries = "offdiag")
print(wide_rows)
print(long_rows)
print(extract_correlations(wide_fit, tier = "unit", entries = "offdiag"))
stopifnot(length(wide_rows$validation_row) == nrow(wide_rows))
```

```julia
using DelimitedFiles, GLLVModels

raw, _ = readdlm("ridge-path-gaussian.csv", ',', Float64; header = true)
wide = (; unit = Int.(raw[:, 1]), a = raw[:, 2], b = raw[:, 3], c = raw[:, 4])
long = (; unit = repeat(wide.unit; inner = 3),
         response = repeat(["a", "b", "c"], length(wide.unit)),
         value = vec(permutedims(hcat(wide.a, wide.b, wide.c))))
wide_fit = gllvm(
    :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    wide; unit = :unit,
)
long_fit = gllvm(@formula(value ~ 1), long;
                 unit = :unit, response = :response, K = 1, keep_data = true)
wide_rows = extract_Sigma_table(wide_fit; entries = :offdiag, format = :report)
long_rows = extract_Sigma_table(
    long_fit; measure = :correlation, entries = :offdiag, format = :report,
)
println(wide_rows)
println(long_rows)
println(extract_correlations(wide_fit; tier = :unit, entries = :offdiag, format = :report))
@assert hasproperty(first(wide_rows), :validation_row)
```

In Julia, `format = :report` selects the displayed table.
Index it to read the full original row. A retained long Gaussian
fit uses the original response labels and covariance estimates.

### [Read total response covariance](@id paired-omega-report)

Use a complete wide Gaussian table `data` with columns `id`, `c`, `a`,
and `b`. Keep that response order when reading both axes of the
covariance and correlation matrices.

```r
fit <- gllvmTMB(
  responses(c, a, b) ~ 1 + latent(1 | id, d = 1, unique = FALSE),
  data, unit = "id", control = gllvmTMBcontrol(se = FALSE)
)
omega <- extract_Omega(fit, tiers = "B", link_residual = "none")
```

```julia
using GLLVModels

fit = gllvm(:(responses(c, a, b) ~ 1 + latent(1 | id, d = 1, unique = false)),
            data; unit = :id)
omega = extract_Omega(fit; rule = :gllvmtmb, tiers = "B", link_residual = "none")
```

For data stored one row per response and unit, use the long formula.
R follows the declared response levels. Julia's long formula
sorts response labels. Supply those fitted labels in that order
and use the matrix names to align the report with the wide result.

```r
stacked <- stack(data[c("c", "a", "b")])
long_data <- data.frame(
  unit = rep(data$id, times = 3L), response = stacked$ind, value = stacked$values
)
fit_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
  long_data, response = "response", unit = "unit", control = gllvmTMBcontrol(se = FALSE)
)
omega_long <- extract_Omega(fit_long, tiers = "B", link_residual = "none")
```

```julia
long_data = (
    unit = repeat(data.id, 3),
    response = repeat(["c", "a", "b"]; inner = length(data.id)),
    value = vcat(data.c, data.a, data.b),
)
fit_long = gllvm(@formula(value ~ 1), long_data; K = 1, response = :response, unit = :unit)
omega_long = extract_Omega(
    fit_long; rule = :gllvmtmb, tiers = "B", link_residual = "none",
    response_names = sort(unique(long_data.response)),
)
```

The report includes `Omega`, `R_Omega`, and the tiers actually summed.
Julia's native `extract_Omega(fit)` gives its covariance matrix.
Use the explicit rule for the named report. Automatic tier selection
requires a fitted covariance tier. An explicitly requested absent
within-unit tier contributes zero fitted covariance.

For a grouped-binomial fit, the default R report adds the link's
residual variance once, after summing the requested tiers. For an
ordinary Poisson fit, supply the original response-by-unit matrix
as `y` so the report can use each response's conditional fitted mean.
Supply `response_names` if the fit does not retain the response labels.
Use `link_residual = "none"` for the fitted covariance alone.

### [Rotate fitted Gaussian loadings](@id paired-loadings-rotation)

Use a complete wide table `data` with columns `d`, `b`, `a`, `c`
and one row per `unit`. With two latent axes, a single named anchor
sets the sign of the first returned axis. The second uses the
response with the largest absolute loading on that axis.

```r
fit <- gllvmTMB(
  responses(d, b, a, c) ~ 1 + latent(1 | unit, d = 2, unique = FALSE),
  data = data, unit = "unit", control = gllvmTMBcontrol(se = FALSE)
)
rotation <- rotate_loadings(fit, method = "varimax", anchor_traits = "c")
table <- extract_rotated_loadings_table(
  fit, method = "varimax", anchor_traits = "c", loading_scale = "standardized"
)
```

```julia
using GLLVModels

fit = gllvm(:(responses(d, b, a, c) ~ 1 + latent(1 | unit, d = 2, unique = false)),
            data; unit = :unit)
rotation = rotate_loadings(fit; method = "varimax", anchor_traits = ["c"])
table = extract_rotated_loadings_table(
    fit; method = "varimax", anchor_traits = ["c"], loading_scale = "standardized",
)
```

The same complete data can also start in long form. R fits the long
formula directly. For Julia's named rotation and score report, group
the measured values into columns using the response and unit keys.
This example requires one value per response and unit.

```r
stacked <- stack(data[c("d", "b", "a", "c")])
long_data <- data.frame(
  unit = rep(data$unit, times = 4L), response = stacked$ind, value = stacked$values
)
rotation_formula <- value ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE)
fit_long <- gllvmTMB(
  rotation_formula, long_data, response = "response", unit = "unit",
  control = gllvmTMBcontrol(se = FALSE)
)
rotation_long <- rotate_loadings(fit_long, method = "varimax", anchor_traits = "c")
table_long <- extract_rotated_loadings_table(
  fit_long, method = "varimax", anchor_traits = "c", loading_scale = "standardized"
)
```

```julia
long_data = (
    unit = repeat(data.unit, 4),
    response = repeat(["d", "b", "a", "c"]; inner = length(data.unit)),
    value = vcat(data.d, data.b, data.a, data.c),
)
units = unique(long_data.unit)
values = Dict(zip(zip(long_data.unit, long_data.response), long_data.value))
@assert length(values) == length(long_data.value) == 4 * length(units)
wide_from_long = (
    unit = units, d = [values[(u, "d")] for u in units],
    b = [values[(u, "b")] for u in units], a = [values[(u, "a")] for u in units],
    c = [values[(u, "c")] for u in units],
)
fit_long = gllvm(:(responses(d, b, a, c) ~ 1 + latent(1 | unit, d = 2, unique = false)),
                 wide_from_long; unit = :unit)
rotation_long = rotate_loadings(fit_long; method = "varimax", anchor_traits = ["c"])
table_long = extract_rotated_loadings_table(
    fit_long; method = "varimax", anchor_traits = ["c"], loading_scale = "standardized",
)
```

The table uses fitted response labels and axis names. Standardization
divides the reported loadings by the fitted response standard
deviations at the unit tier. The axis variance columns still describe
the raw rotated loadings. Use `method = "promax"` for an oblique
rotation, or `method = "none"` to read the fitted axes in their
original order and signs. Julia uses the design and responses
retained by the fit to compute the unit scores.

### [Plot rotated Gaussian loadings](@id paired-rotated-loading-plot)

Pass the fitted model from the [rotation example](#paired-loadings-rotation)
to draw the same response-by-axis heatmap in R and Julia.

```r
figure <- plot_rotated_loadings(fit, digits = 3)
ggplot2::ggsave("rotated-loadings-r.svg", figure, device = grDevices::svg,
                width = 7, height = 4)
```

```julia
figure = plot_rotated_loadings(fit; digits = 3)
open(io -> show(io, MIME"image/svg+xml"(), figure), "rotated-loadings.svg", "w")
```

Both calls standardize loadings by default. The axis percentages describe
the raw rotated loadings. To draw a table you already computed, pass it
as the first argument. The figure uses the loadings already in that table.
Use `sort = "trait"` in R or `sort = :response` in Julia to keep the table's
response order.

![Standardized rotated loadings for four Gaussian responses](assets/rotated-loadings.svg)

### [Compare loading-constraint suggestions](@id paired-loading-constraints)

Use the same complete wide table as in the
[loading rotation example](#paired-loadings-rotation).
Fit the exploratory Gaussian model before comparing suggestions.
In R, keep the standard errors for the Wald method.

```r
fit <- gllvmTMB(
  responses(d, b, a, c) ~ 1 + latent(1 | unit, d = 2, unique = FALSE),
  data = data, unit = "unit"
)
comparison <- suggest_lambda_constraints(fit)
wald <- comparison$suggestions[["wald_retention"]]
```

```julia
using GLLVModels

fit = gllvm(:(responses(d, b, a, c) ~ 1 + latent(1 | unit, d = 2, unique = false)),
            data; unit = :unit)
comparison = suggest_lambda_constraints(fit)
wald = comparison.suggestions["wald_retention"]
```

For long input, refit the R long formula with standard errors enabled.
In Julia, pass the model fitted from the keyed reshaping in the
[rotation example](#paired-loadings-rotation).

```r
fit_long <- gllvmTMB(
  rotation_formula, long_data, response = "response", unit = "unit"
)
comparison_long <- suggest_lambda_constraints(fit_long)
wald_long <- comparison_long$suggestions[["wald_retention"]]
```

```julia
comparison_long = suggest_lambda_constraints(fit_long)
wald_long = comparison_long.suggestions["wald_retention"]
```

The default comparison includes a standardized varimax threshold and
Wald retention. The latter uses uncertainty in the standardized
loadings, holding the fitted rotation fixed. Julia evaluates the
observed information with the saved fixed-effect design. Rows of
each constraint matrix follow fitted responses and columns follow
the factors. A zero pins an entry. R uses `NA` for free entries, and
Julia uses `NaN` when passing the matrix to its fitter.

Use `suggest_lambda_constraint(fit; convention = "wald_retention")`
in Julia to request only the named Wald suggestion. The wide methods
cover the checked shared Gaussian unit tier. Julia's matrix fitter
can apply these constraints in a zero-mean refit of centered responses.
A confirmatory refit with an explicit fixed-effect design is a
separate fitting route.

### [Build a confirmatory loading constraint](@id paired-confirmatory-loading-builder)

Name the responses in fitted loading-row order. Assign groups A and B
to axes 1 and 2. The unassigned response stays free. Pass the result
as the unit loading constraint when fitting a confirmatory model.

```r
library(gllvmTMB)
response_names <- c("a", "b", "c", "d", "e")
group <- c("A", "B", "A", "B", NA)
loads_on <- list(A = 1L, B = 2L)
free <- confirmatory_lambda(response_names, group, 2L, loads_on)
anchored <- confirmatory_lambda(response_names, group, 2L, loads_on, NULL)
print(free)
print(anchored)
```

```julia
using GLLVModels
response_names = ["a", "b", "c", "d", "e"]
group = ["A", "B", "A", "B", missing]
loads_on = (; A = 1, B = 2)
free = confirmatory_lambda(response_names, group, 2, loads_on)
anchored = confirmatory_lambda(response_names, group, 2, loads_on, nothing)
display(free)
display(anchored)
```

Both zero the axes excluded by the group assignment. The free cells are
`NA` in R and `NaN` in Julia. The default leaves the permitted loadings
free. Explicit `NULL` in R or `nothing` in Julia chooses an anchor at or
below the loading diagonal for each assigned axis.

### [Read confirmatory loading intervals and flags](@id paired-loading-intervals)

For this zero-mean Gaussian fit, use the complete table `data` from
the [rotation example](#paired-loadings-rotation), with each response
column centered first. Pin the first response's second loading to
zero and leave the other entries free.

```r
labels <- c("d", "b", "a", "c")
M <- matrix(NA_real_, 4, 2, dimnames = list(labels, c("f1", "f2")))
M[1, 2] <- 0
fit <- gllvmTMB(
  responses(d, b, a, c) ~ 0 + latent(1 | unit, d = 2, unique = FALSE),
  data = data, unit = "unit", lambda_constraint = list(unit = M)
)
intervals <- loading_ci(fit, method = "wald", loading_scale = "standardized")
flags <- flag_unreliable_loadings(intervals, null_region = c(-0.2, 0.2))
```

```julia
using GLLVModels

response_names = ["d", "b", "a", "c"]
Y = permutedims(hcat(data.d, data.b, data.a, data.c))
M = fill(NaN, 4, 2)
M[1, 2] = 0
fit = gllvm(@formula(value ~ 0), Y, (;); K = 2, lambda_constraint = M)
intervals = loading_ci(fit; y = Y, response_names,
                       method = "wald", loading_scale = "standardized")
flags = flag_unreliable_loadings(intervals; null_region = (-0.2, 0.2))
```

The named Julia call takes the fitted response matrix as a keyword.
The standardized estimate divides the loading by the response SD
from the fitted unit covariance. It excludes the Gaussian observation
residual. Use `"wald"` for symmetric intervals or `"wald_asym"` for
Fisher-z intervals on this scale. The flags indicate overlap with the
chosen null region. A pinned loading has a missing flag.

### [Plot loading confidence eyes](@id paired-loading-confidence-eyes)

Fit the same zero-mean Gaussian model with one latent axis in either
layout. Use the [Gaussian unit data](assets/gaussian-unit-effect-sd.csv),
center the selected responses and pin the raw loading for `a` to 0.65.

```r
wide <- read.csv("gaussian-unit-effect-sd.csv")
names(wide)[1] <- "unit"
labels <- c("a", "b", "c")
wide[labels] <- lapply(wide[labels], function(v) v - mean(v))
long <- stack(wide[labels])
names(long) <- c("value", "response")
long$unit <- rep(wide$unit, length(labels))
pins <- matrix(c(0.65, NA, NA), ncol = 1, dimnames = list(labels, "LV1"))

wide_fit <- gllvmTMB(
  responses(a, b, c) ~ 0 + latent(1 | unit, d = 1, unique = FALSE),
  data = wide, unit = "unit", lambda_constraint = list(unit = pins)
)
long_fit <- gllvmTMB(
  value ~ 0 + latent(0 + response | unit, d = 1, unique = FALSE),
  data = long, response = "response", unit = "unit",
  lambda_constraint = list(unit = pins)
)
figure <- plot_loadings_confidence_eye(
  long_fit, conf_level = 0.90, loading_scale = "raw",
  null_region = c(-0.2, 0.2)
)
ggplot2::ggsave("loading-confidence-eye-r.svg", figure, device = grDevices::svg,
                width = 7, height = 5)
```

```julia
using DelimitedFiles, GLLVModels, Statistics

data, _ = readdlm("gaussian-unit-effect-sd.csv", ',', Float64; header = true)
values = data[:, 2:4] .- mean(data[:, 2:4]; dims = 1)
ids = Int.(data[:, 1])
wide = (; unit = ids, a = values[:, 1], b = values[:, 2], c = values[:, 3])
long = (; unit = repeat(ids, 3),
         response = repeat(["a", "b", "c"]; inner = length(ids)),
         value = vec(values))
pins = reshape([0.65, NaN, NaN], 3, 1)

wide_fit = gllvm(:(responses(a, b, c) ~ 0 + latent(1 | unit, d = 1, unique = false)),
                 wide; unit = :unit, lambda_constraint = (unit = pins,))
long_fit = gllvm(:(value ~ 0 + latent(0 + response | unit, d = 1, unique = false)),
                 long; response = :response, unit = :unit, lambda_constraint = (unit = pins,))
figure = plot_loadings_confidence_eye(
    long_fit; conf_level = 0.90, loading_scale = :raw, null_region = (-0.2, 0.2),
)
open(io -> show(io, MIME"image/svg+xml"(), figure), "loading-confidence-eye.svg", "w")
```

Pass `wide_fit` to draw the same plot from the wide table. Each
lens spans a reported interval. The band marks the selected null
region, and the hollow circles mark the fitted estimates. The pinned
raw loading is a point at 0.65. A standardized loading can still have
uncertainty from the fitted response SD.

![Raw loading confidence eyes with a null-region band](assets/loading-confidence-eye.svg)

### [Profile a confirmatory Gaussian loading](@id paired-confirmatory-loading-profile)

Center the three columns from the
[Gaussian unit data](assets/gaussian-unit-effect-sd.csv) before
fitting a zero-mean model. Pin the first loading to 0.65 and profile
the second one. In Julia the matrix rows follow `responses(...)`
for the wide formula and sorted response labels for the long formula.

```r
library(gllvmTMB)
wide <- read.csv("gaussian-unit-effect-sd.csv")
names(wide)[1] <- "unit"
labels <- c("a", "b", "c")
wide[labels] <- lapply(wide[labels], function(x) x - mean(x))
long <- do.call(rbind, lapply(labels, function(label) {
  data.frame(unit = wide$unit, response = label, value = wide[[label]])
}))
M <- matrix(c(0.65, NA_real_, NA_real_), ncol = 1,
            dimnames = list(labels, "LV1"))
wide_fit <- gllvmTMB(
  responses(a, b, c) ~ 0 + latent(1 | unit, d = 1, unique = FALSE), wide,
  unit = "unit", lambda_constraint = list(unit = M)
)
long_fit <- gllvmTMB(
  value ~ 0 + latent(0 + response | unit, d = 1, unique = FALSE), long,
  response = "response", unit = "unit", lambda_constraint = list(unit = M)
)
wide_profile <- loading_profile(wide_fit, entries = cbind(2, 1), n_grid = 7)
long_profile <- loading_profile(long_fit, entries = cbind(2, 1), n_grid = 7)
plot(wide_profile)
plot(long_profile)
```

```julia
using DelimitedFiles, GLLVModels, Statistics
raw, _ = readdlm("gaussian-unit-effect-sd.csv", ',', Float64; header = true)
centered = raw[:, 2:4] .- mean(raw[:, 2:4]; dims = 1)
wide = (unit = Int.(raw[:, 1]), a = centered[:, 1],
        b = centered[:, 2], c = centered[:, 3])
long = (unit = repeat(wide.unit, 3),
        response = repeat(["a", "b", "c"]; inner = length(wide.unit)),
        value = vec(centered))
M = reshape([0.65, missing, missing], 3, 1)
wide_fit = gllvm(
    :(responses(a, b, c) ~ 0 + latent(1 | unit, d = 1, unique = false)), wide;
    unit = :unit, lambda_constraint = (unit = M,),
)
long_fit = gllvm(
    :(value ~ 0 + latent(0 + response | unit, d = 1, unique = false)), long;
    response = :response, unit = :unit, lambda_constraint = (unit = M,),
)
wide_profile = loading_profile(wide_fit; entries = reshape([2, 1], 1, 2), n_grid = 7)
long_profile = loading_profile(long_fit; entries = reshape([2, 1], 1, 2), n_grid = 7)
display(wide_profile.plot)
display(long_profile.plot)
```

A row of `entries` gives the one-based response and axis positions.
A numeric constraint fixes a loading. Use `NA` in R and `missing`
or `NaN` in Julia for free entries. Julia keeps the curve rows in
`profile.table` and draws the likelihood-ratio curves in `profile.plot`.
Use `interval = false` to omit the interpolated bounds in Julia.
A bound is drawn only when adjacent grid points bracket the cutoff.

For these formula calls, `grid_extent` is the full width in loading
standard errors as in R. The Julia matrix method with an explicit
response matrix uses it as a half-width. The formula route covers
complete zero-mean Gaussian data and one shared unit loading block.

### [Report confirmatory loading intervals](@id paired-confirmatory-loading-intervals)

Use either fitted model from the preceding example. The default Wald
table and the explicit profile table both retain the response and axis
labels. To use the fallback profile grid, refit with the standard-error
option off. Here the skipped-SE example uses the same wide formula.

```r
wide_wald <- loading_ci(wide_fit, conf_level = 0.9)
long_wald <- loading_ci(long_fit, conf_level = 0.9)
wide_intervals <- loading_ci(wide_fit, method = "profile", conf_level = 0.9)
long_intervals <- loading_ci(long_fit, method = "profile", conf_level = 0.9)
wide_no_se <- gllvmTMB(
  responses(a, b, c) ~ 0 + latent(1 | unit, d = 1, unique = FALSE), wide,
  unit = "unit", lambda_constraint = list(unit = M),
  control = gllvmTMBcontrol(se = FALSE)
)
no_se_intervals <- loading_ci(wide_no_se, method = "profile", conf_level = 0.9)
```

```julia
wide_wald = loading_ci(wide_fit; conf_level = 0.9)
long_wald = loading_ci(long_fit; conf_level = 0.9)
wide_intervals = loading_ci(wide_fit; method = :profile, conf_level = 0.9)
long_intervals = loading_ci(long_fit; method = :profile, conf_level = 0.9)
wide_no_se = gllvm(
    :(responses(a, b, c) ~ 0 + latent(1 | unit, d = 1, unique = false)), wide;
    unit = :unit, lambda_constraint = (unit = M,), se = false,
)
no_se_intervals = loading_ci(wide_no_se; method = :profile, conf_level = 0.9)
```

Profile intervals use raw loading units. A numeric pin has identical
lower and upper bounds and status `pinned`. Free entries carry the
bounds found on the sampled curve. On the fallback grid, an available
profile interval can appear with `pd_hessian` false and a missing
standard error. The wider grid can change the interpolated endpoints.
For either formula fit, `flag_unreliable_loadings(fit; method = :profile)`
flags intervals that overlap the default null region from −0.1 to 0.1.
Explicitly pinned entries have a missing flag.

### [Fit Gaussian measurements with known sampling covariance](@id paired-known-sampling-gaussian)

Pass the sampling covariance separately as `known_V`. In long data
its two axes follow the retained input rows. In wide data they follow
input units, with the columns ordered by `responses(...)` within each
unit. The example uses the same Gaussian measurements and covariance
in both layouts, so change both matrix axes when switching layouts.

```r
library(gllvmTMB)
ids <- sprintf("u%02d", 1:8)
k <- seq_len(24)
wide_y <- matrix(rep(c(0.4, -0.3, 0.7), each = 8) + 0.4*sin(k) + 0.13*cos(2*k), 8, 3)
long <- data.frame(unit = rep(ids, 3),
                   response = rep(c("a", "b", "c"), each = 8),
                   value = as.vector(wide_y))
wide <- data.frame(unit = ids, a = wide_y[, 1], b = wide_y[, 2], c = wide_y[, 3])
V <- diag(0.015 + 0.001*k) + 0.004*tcrossprod(cos(k))
order_wide <- order(long$unit, long$response)
V_wide <- V[order_wide, order_wide]

long_fit <- gllvmTMB(
  value ~ 0 + response + meta_V(V = V), long,
  unit = "unit", response = "response", known_V = V
)
wide_fit <- gllvmTMB(
  responses(a, b, c) ~ 1 + meta_V(V = V_wide), wide,
  unit = "unit", known_V = V_wide
)
logLik(long_fit)
logLik(wide_fit)
```

```julia
using GLLVModels, LinearAlgebra
ids = ["u" * lpad(string(i), 2, '0') for i in 1:8]
k = 1:24
wide_y = reshape(repeat([0.4, -0.3, 0.7]; inner = 8) .+
                 0.4 .* sin.(k) .+ 0.13 .* cos.(2 .* k), 8, 3)
long = (unit = repeat(ids, 3), response = repeat(["a", "b", "c"]; inner = 8),
        value = vec(wide_y))
wide = (unit = ids, a = wide_y[:, 1], b = wide_y[:, 2], c = wide_y[:, 3])
V = Matrix(Diagonal(0.015 .+ 0.001 .* k)) + 0.004 .* (cos.(k) * cos.(k)')
order_wide = sortperm(collect(zip(long.unit, long.response)))
V_wide = V[order_wide, order_wide]

long_fit = gllvm(
    :(value ~ 0 + response + meta_V(V)), long;
    unit = :unit, response = :response, known_V = V,
)
wide_fit = gllvm(
    :(responses(a, b, c) ~ 1 + meta_V(V_wide)), wide;
    unit = :unit, known_V = V_wide,
)
loglikelihood(long_fit)
loglikelihood(wide_fit)
```

If a response value is missing, supply the covariance for just the
retained measurements. Use `modelmatrix(fit)` to inspect the fitted
design, and `vcov(fit)` for the fixed-effect covariance. Julia's
`predict(fit; format = :table)` labels the conditional training
predictions. Use `re_form = :zero` for fixed means only, corresponding
to `re_form = ~0` in R. Fresh prediction takes a long table with
response labels. Its sampling effects are unavailable, so use
`re_form = :zero` to request fixed means without a warning.

### [Fit Poisson counts with known sampling covariance](@id paired-known-sampling-poisson)

Use the row order and two covariance matrices from the
[Gaussian example](#paired-known-sampling-gaussian). The Poisson
model adds the sampling effect to the log predictor. This example
uses deterministic counts in both layouts.

```r
as_count <- function(x) as.integer(pmax(0, round(2 + 3*x)))
long_counts <- transform(long, value = as_count(value))
wide_counts <- wide
wide_counts[c("a", "b", "c")] <- lapply(wide[c("a", "b", "c")], as_count)

long_count_fit <- gllvmTMB(
  value ~ 0 + response + meta_V(V = V), long_counts,
  unit = "unit", response = "response", known_V = V, family = poisson()
)
wide_count_fit <- gllvmTMB(
  responses(a, b, c) ~ 1 + meta_V(V = V_wide), wide_counts,
  unit = "unit", known_V = V_wide, family = poisson()
)
long_count_mean <- predict(long_count_fit, type = "response")
wide_count_link <- predict(wide_count_fit, type = "link")
```

```julia
using Distributions: Poisson
as_count(x) = max(0, round(Int, 2 + 3*x))
long_counts = merge(long, (; value = as_count.(long.value)))
wide_counts = (unit = wide.unit, a = as_count.(wide.a),
               b = as_count.(wide.b), c = as_count.(wide.c))

long_count_fit = gllvm(
    :(value ~ 0 + response + meta_V(V)), long_counts;
    unit = :unit, response = :response, known_V = V, family = Poisson(),
)
wide_count_fit = gllvm(
    :(responses(a, b, c) ~ 1 + meta_V(V_wide)), wide_counts;
    unit = :unit, known_V = V_wide, family = Poisson(),
)
long_count_mean = predict(long_count_fit; type = :response, format = :table)
wide_count_link = predict(wide_count_fit; type = :link, format = :table)
```

On the fitted rows, `predict(fit)` defaults to the conditional link.
The response prediction and `fitted(fit)` return its exponential.
For new rows, pass a long table
with response labels. Use `re_form = :zero` in Julia or
`re_form = ~0` in R to explicitly request fixed predictions.
The Poisson fit reports fixed-effect uncertainty on the log scale.

### [Fit two Gaussian kernels with zero observation SD](@id paired-exact-kernel-pair)

Use the [simulated paired-kernel data](assets/exact-kernel-pair.csv).
This model fixes the observation SD at zero. It fits separate response
covariances for two named rank-one kernels, each with a unique diagonal.
The known sampling covariance is an additional term. In wide data,
put both of its axes in unit-first order, with the responses in formula
order within each unit.

```r
library(gllvmTMB)
long <- read.csv("exact-kernel-pair.csv")
ids <- unique(long$unit)
i <- seq_along(ids)
K_phy <- 0.65^abs(outer(i, i, `-`))
K_tip <- 0.20^abs(outer(i, i, `-`))
dimnames(K_phy) <- dimnames(K_tip) <- list(ids, ids)
V <- diag(long$sampling_var)
wide_order <- order(long$unit, long$response)
V_wide <- V[wide_order, wide_order]
wide <- reshape(long[c("unit", "response", "value")],
                idvar = "unit", timevar = "response", direction = "wide")
names(wide) <- c("unit", "t1", "t2", "t3")

long_fit <- gllvmTMB(
  value ~ 0 + response +
    kernel_latent(unit, K = K_phy, d = 1, name = "phy", unique = TRUE) +
    kernel_latent(unit, K = K_tip, d = 1, name = "tip", unique = TRUE) +
    meta_V(V = V), long,
  unit = "unit", response = "response", known_sigma_eps = 0, known_V = V
)
wide_fit <- gllvmTMB(
  responses(t1, t2, t3) ~ 1 +
    kernel_latent(unit, K = K_phy, d = 1, name = "phy", unique = TRUE) +
    kernel_latent(unit, K = K_tip, d = 1, name = "tip", unique = TRUE) +
    meta_V(V = V_wide), wide,
  unit = "unit", known_sigma_eps = 0, known_V = V_wide
)
long_phy <- extract_Sigma(long_fit, level = "phy")
wide_tip <- extract_Sigma(wide_fit, level = "tip")
```

```julia
using GLLVModels, DelimitedFiles, LinearAlgebra
raw, _ = readdlm("exact-kernel-pair.csv", ',', Any; header = true)
long = (unit = String.(raw[:, 1]), response = String.(raw[:, 2]),
        value = Float64.(raw[:, 3]))
ids = unique(long.unit)
n = length(ids)
i = collect(1:n)
K_phy = 0.65 .^ abs.(i .- i')
K_tip = 0.20 .^ abs.(i .- i')
V = Matrix(Diagonal(Float64.(raw[:, 4])))
wide_order = sortperm(collect(zip(long.unit, long.response)))
V_wide = V[wide_order, wide_order]
wide = (unit = ids, t1 = long.value[1:n],
        t2 = long.value[n+1:2n], t3 = long.value[2n+1:3n])
kernels = (; K_phy, K_tip)

long_fit = gllvm(
    :(value ~ 0 + response +
      kernel_latent(unit, K = K_phy, d = 1, name = "phy", unique = true) +
      kernel_latent(unit, K = K_tip, d = 1, name = "tip", unique = true) +
      meta_V(V)), long;
    unit = :unit, response = :response, known_sigma_eps = 0, known_V = V,
    kernel_env = kernels, kernel_labels = ids,
)
wide_fit = gllvm(
    :(responses(t1, t2, t3) ~ 1 +
      kernel_latent(unit, K = K_phy, d = 1, name = "phy", unique = true) +
      kernel_latent(unit, K = K_tip, d = 1, name = "tip", unique = true) +
      meta_V(V_wide)), wide;
    unit = :unit, known_sigma_eps = 0, known_V = V_wide,
    kernel_env = kernels, kernel_labels = ids,
)
long_phy = extract_Sigma(long_fit; level = :phy)
wide_tip = extract_Sigma(wide_fit; level = :tip)
```

The example reports a boundary fit because some unique variances
are zero. Use the names `phy` and `tip` to select the two covariance
components. For their unique variances, use `part = :unique` in Julia
or `part = "unique"` in R. Training predictions report fixed means
on this exact route. For fresh long rows, request fixed means explicitly
with `re_form = :zero` in Julia or `re_form = ~0` in R.

#### [Use different ranks and explicit unit weights](@id paired-exact-mixed-kernel-pair)

Use the same data and matrices from the previous example. Give the
`phy` kernel two latent dimensions and keep one for `tip`.

```r
mixed_long <- gllvmTMB(
  value ~ 0 + response +
    kernel_latent(unit, K = K_phy, d = 2, name = "phy", unique = TRUE) +
    kernel_latent(unit, K = K_tip, d = 1, name = "tip", unique = TRUE) +
    meta_V(V = V), long,
  unit = "unit", response = "response", known_sigma_eps = 0,
  known_V = V, weights = rep(1, nrow(long))
)
mixed_wide <- gllvmTMB(
  responses(t1, t2, t3) ~ 1 +
    kernel_latent(unit, K = K_phy, d = 2, name = "phy", unique = TRUE) +
    kernel_latent(unit, K = K_tip, d = 1, name = "tip", unique = TRUE) +
    meta_V(V = V_wide), wide,
  unit = "unit", known_sigma_eps = 0,
  known_V = V_wide, weights = rep(1, nrow(wide))
)
```

```julia
mixed_long = gllvm(
    :(value ~ 0 + response +
      kernel_latent(unit, K = K_phy, d = 2, name = "phy", unique = true) +
      kernel_latent(unit, K = K_tip, d = 1, name = "tip", unique = true) +
      meta_V(V)), long;
    unit = :unit, response = :response, known_sigma_eps = 0,
    known_V = V, weights = ones(length(long.unit)),
    kernel_env = kernels, kernel_labels = ids,
)
mixed_wide = gllvm(
    :(responses(t1, t2, t3) ~ 1 +
      kernel_latent(unit, K = K_phy, d = 2, name = "phy", unique = true) +
      kernel_latent(unit, K = K_tip, d = 1, name = "tip", unique = true) +
      meta_V(V_wide)), wide;
    unit = :unit, known_sigma_eps = 0,
    known_V = V_wide, weights = ones(length(wide.unit)),
    kernel_env = kernels, kernel_labels = ids,
)
```

Supply one weight per original input row. The wide row carries the
same weight for all its responses. Retained measurements require a
weight of one. If a long response is dropped, keep its position in
the weight vector and remove its row and column from `known_V`.
On this boundary fit, both packages report unavailable fixed-effect
covariance and standard errors. R's raw TMB report can still contain
finite values when its Hessian is indefinite.

#### [Keep prediction positions for missing responses](@id paired-exact-kernel-include)

Use the same data and matrices as above. Suppose unit `u04` has
no measured responses. Set `missing = miss_control(response = "include")`
to keep those positions in the training predictions.

```r
long_missing <- long
long_missing$value[long_missing$unit == "u04"] <- NA_real_
wide_missing <- wide
wide_missing[wide_missing$unit == "u04", c("t1", "t2", "t3")] <- NA_real_

keep_long <- gllvmTMB(
  value ~ 0 + response +
    kernel_latent(unit, K = K_phy, d = 1, name = "phy", unique = TRUE) +
    kernel_latent(unit, K = K_tip, d = 1, name = "tip", unique = TRUE) +
    meta_V(V = V), long_missing,
  unit = "unit", response = "response", known_sigma_eps = 0, known_V = V,
  missing = miss_control(response = "include")
)
keep_wide <- gllvmTMB(
  responses(t1, t2, t3) ~ 1 +
    kernel_latent(unit, K = K_phy, d = 1, name = "phy", unique = TRUE) +
    kernel_latent(unit, K = K_tip, d = 1, name = "tip", unique = TRUE) +
    meta_V(V = V_wide), wide_missing,
  unit = "unit", known_sigma_eps = 0, known_V = V_wide,
  missing = miss_control(response = "include")
)
long_predictions <- predict(keep_long)
wide_predictions <- predict(keep_wide)
```

```julia
missing_long = long.unit .== "u04"
long_missing = merge(long, (value = ifelse.(missing_long, missing, long.value),))
missing_wide = wide.unit .== "u04"
wide_missing = merge(wide, (
    t1 = ifelse.(missing_wide, missing, wide.t1),
    t2 = ifelse.(missing_wide, missing, wide.t2),
    t3 = ifelse.(missing_wide, missing, wide.t3),
))
keep_long = gllvm(
    :(value ~ 0 + response +
      kernel_latent(unit, K = K_phy, d = 1, name = "phy", unique = true) +
      kernel_latent(unit, K = K_tip, d = 1, name = "tip", unique = true) +
      meta_V(V)), long_missing;
    unit = :unit, response = :response, known_sigma_eps = 0, known_V = V,
    missing = miss_control(response = "include"),
    kernel_env = kernels, kernel_labels = ids,
)
keep_wide = gllvm(
    :(responses(t1, t2, t3) ~ 1 +
      kernel_latent(unit, K = K_phy, d = 1, name = "phy", unique = true) +
      kernel_latent(unit, K = K_tip, d = 1, name = "tip", unique = true) +
      meta_V(V_wide)), wide_missing;
    unit = :unit, known_sigma_eps = 0, known_V = V_wide,
    missing = miss_control(response = "include"),
    kernel_env = kernels, kernel_labels = ids,
)
long_predictions = predict(keep_long; format = :table)
wide_predictions = predict(keep_wide; format = :table)
```

Both layouts fit 69 measured responses and predict all 72 positions.
Supply the full `known_V` for this policy, in the original order for
the chosen layout. The likelihood uses its measured principal
submatrix. The model frame and design matrix also contain 69 rows.
If using weights, supply one per input row and set them all to one,
including rows with missing responses.

### [Report covariance from a named Gaussian kernel](@id paired-structured-omega)

The [example response table](assets/phylo-indep-responses.csv) has
responses `a`, `b`, `c`, `d`, a common predictor `x`, a row identifier
`unit`, and a grouping column `cluster`. Read it as `wide`.
For the example kernel, order the cluster labels from `g01` to `g16`
and set entry `(i, j)` of `K` to `exp(-0.4 * abs(i - j))`.
Supply the labels on both matrix axes in R and as `kernel_labels` in Julia.

```r
fit <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + shared(x) + kernel_latent(cluster, K = K, d = 2, name = "cross"),
  data = wide, unit = "unit"
)
omega <- extract_Omega(fit, tiers = "cross")
```

```julia
using GLLVModels

fit = gllvm(
    :(responses(a, b, c, d) ~ 1 + shared(x) + kernel_latent(cluster, K, d = 2, name = "cross")),
    wide; unit = :unit, kernel_env = (; K), kernel_labels,
)
omega = extract_Omega(fit; rule = :gllvmtmb, tiers = "cross",
                      response_names = ["a", "b", "c", "d"])
```

In long data, each response row carries the same unit, predictor
and kernel grouping label as its wide source row. The response
terms give separate intercepts, and the main effect of `x` gives
one slope shared by all responses.

```r
labels <- c("a", "b", "c", "d")
stacked <- stack(wide[labels])
long_data <- data.frame(
  unit = rep(wide$unit, times = length(labels)),
  cluster = rep(wide$cluster, times = length(labels)),
  x = rep(wide$x, times = length(labels)),
  response = stacked$ind, value = stacked$values
)
fit_long <- gllvmTMB(
  value ~ 0 + response + x + kernel_latent(cluster, K = K, d = 2, name = "cross"),
  data = long_data, response = "response", unit = "unit"
)
omega_long <- extract_Omega(fit_long, tiers = "cross")
```

```julia
labels = ["a", "b", "c", "d"]
long_data = (
    unit = repeat(wide.unit, length(labels)),
    cluster = repeat(wide.cluster, length(labels)),
    x = repeat(wide.x, length(labels)),
    response = repeat(labels; inner = length(wide.unit)),
    value = vcat(wide.a, wide.b, wide.c, wide.d),
)
fit_long = gllvm(
    :(value ~ 0 + response + x + kernel_latent(cluster, K, d = 2, name = "cross")),
    long_data; response = :response, unit = :unit, kernel_env = (; K), kernel_labels,
)
omega_long = extract_Omega(fit_long; rule = :gllvmtmb, tiers = "cross", response_names = labels)
```

For one kernel, automatic selection reports the tier as `"phy"`.
Use the fitted name `"cross"` to include the source note. The covariance
axes describe responses and use their fitted order. The matrix measures
covariance of the fitted loadings. The grouping covariance `K` defines
how those loadings combine across groups in the fitted model.

### Bootstrap independent temporal models

See [Bootstrap with matched seeds](@ref) for paired R and Julia calls
on unreplicated Gaussian temporal models. Julia accepts
`bootstrap_temporal(fit; n_boot = 3, seed = 260931, rule = :gllvmtmb)`.
The explicit rule selects the pinned replicate seeds and normal draws.
The fitted parameters and optimizer remain those of the fitted engine.

### [Report phylogenetic signal](@id paired-phylo-signal)

Continue with the [single Gaussian kernel fit](#paired-structured-omega).
The report describes phylogenetic signal on the fitted latent scale.
With one kernel and no non-phylogenetic cluster effect, the signal
`H2` is one for each response with positive fitted variance.

```r
signal <- extract_phylo_signal(fit, link_residual = "auto")
```

```julia
signal = extract_phylo_signal(fit; rule = :gllvmtmb, link_residual = "auto",
                             response_names = ["a", "b", "c", "d"])
```

The same report works on the long fit from that example.

```r
signal_long <- extract_phylo_signal(fit_long, link_residual = "auto")
```

```julia
signal_long = extract_phylo_signal(fit_long; rule = :gllvmtmb, link_residual = "auto",
                                  response_names = labels)
```

The auto option adds a `link_residual` share column. It is zero here
because these responses are Gaussian. The default point report omits
that column. Supply `response_names` in fitted order for the Julia
table. These examples report point estimates. Julia's named Gaussian
report currently supports a bare phylogenetic tier or one dense kernel.

### [Report phylogenetic signal with crossed groups](@id paired-crossed-phylo-signal)

A crossed table has one `value` per response, cluster and unit
combination. The kernel `K` describes relatedness among clusters.
The model also estimates an independent diagonal at that grouping
and a separate rank-one effect among units.

```r
fit <- gllvmTMB(
  value ~ 0 + response + phylo_latent(cluster, d = 1, vcv = K) +
    indep(0 + response | cluster) + latent(0 + response | unit, d = 1, unique = FALSE),
  data = data, unit = "unit", cluster = "cluster", response = "response",
  control = gllvmTMBcontrol(se = FALSE)
)
signal <- extract_phylo_signal(fit)
```

In Julia, use a separate `measurement_unit` column to identify each
cluster and unit combination. The original unit and cluster IDs still
determine the model sources. Here `cluster_ids` and `unit_ids` have
one entry per measurement unit in sorted measurement-unit order.
The cluster indices follow the rows and columns of `K`.

```julia
using GLLVModels, LinearAlgebra

sources = [
    SourceCovariance(K; groups = cluster_ids, name = :phy, mode = :latent, rank = 1),
    SourceCovariance(Matrix{Float64}(I, size(K)...);
                     groups = cluster_ids, name = :cluster, mode = :indep),
    SourceCovariance(Matrix{Float64}(I, maximum(unit_ids), maximum(unit_ids));
                     groups = unit_ids, name = :unit, mode = :latent, rank = 1),
]
fit = gllvm(@formula(value ~ 1), data;
            response = :response, unit = :measurement_unit, sources)
signal = extract_phylo_signal(fit; rule = :gllvmtmb, phylo_level = :phy,
                             cluster_level = :cluster, response_names = response_labels)
```

The formula intercept gives each response its own intercept. Supply
`response_labels` in the sorted order used by Julia's long-form fit.
The two source selectors identify the phylogenetic variance and the
independent diagonal on the same cluster grouping. Both enter `V_eta`.
The separately fitted unit effect stays outside this denominator.
The `Psi` column is the share attributable to the cluster diagonal.

### [Report uncertainty for phylogenetic signal](@id paired-phylo-signal-intervals)

Use replicated measurement units within each cluster. These examples use a
unit-diagonal phylogenetic covariance `K`, with `kernel_labels` in matrix order.
`wide` has response columns `second` and `first`. `long` has the same measurements
in `value`, with the response name in `response`. Both have `unit` and `cluster`.

```r
wide_fit <- gllvmTMB(
  responses(second, first) ~ 1 + phylo_indep(1 | cluster, vcv = K) + indep(1 | cluster),
  wide, unit = "unit", cluster = "cluster"
)
long_fit <- gllvmTMB(
  value ~ 0 + response + phylo_indep(0 + response | cluster, vcv = K) +
    indep(0 + response | cluster),
  long, unit = "unit", cluster = "cluster", response = "response"
)
wide_signal <- profile_ci_phylo_signal(wide_fit, level = 0.90)
long_signal <- profile_ci_phylo_signal(long_fit, level = 0.90)
```

```julia
wide_fit = gllvm(
    :(responses(second, first) ~ 1 + phylo_indep(1 | cluster, vcv = K) + indep(1 | cluster)),
    wide; unit = :unit, kernel_env = (; K), kernel_labels,
)
long_fit = gllvm(
    :(value ~ 0 + response + phylo_indep(0 + response | cluster, vcv = K) +
      indep(0 + response | cluster)),
    long; unit = :unit, response = :response, cluster = :cluster,
    kernel_env = (; K), kernel_labels,
)
wide_signal = profile_ci_phylo_signal(wide_fit; level = 0.90)
long_signal = profile_ci_phylo_signal(long_fit; level = 0.90)
```

The signal is the phylogenetic share of the two cluster variances. The
observation residual stays outside the ratio. On this fitted representation,
the R profile request returns the numeric Wald fallback. Both tables identify
the interval as `wald(numeric)` and report responses in fitted order.
In Julia, `extract_phylo_signal(long_fit; phylo_level = :phy, cluster_level = :cluster,
ci = true, method = :wald, conf_level = 0.90)` adds the same endpoints to
the point report.

### [Profile the diagonal phylogenetic share](@id paired-phylo-diagonal-profile)

The [same measurements](assets/phylo-signal-profile.csv) can be fitted from a
wide or long table. Both formulas use a rank-one phylogenetic component, a
phylogenetic diagonal and an independent cluster diagonal. The profile
estimates the phylogenetic diagonal divided by the sum of both diagonals.
The fitted likelihood still includes the rank-one component.

```r
library(gllvmTMB)
long <- read.csv("phylo-signal-profile.csv")
wide <- reshape(long, idvar = c("unit", "cluster"),
                timevar = "response", direction = "wide")
names(wide) <- sub("^value[.]", "", names(wide))
groups <- sort(unique(long$cluster))
K <- 0.72^abs(outer(seq_along(groups), seq_along(groups), "-"))
dimnames(K) <- list(groups, groups)
wide_fit <- gllvmTMB(
  responses(first, second, third) ~ 1 + phylo_latent(cluster, d = 1, vcv = K, unique = TRUE) +
    indep(1 | cluster),
  wide, unit = "unit", cluster = "cluster"
)
long_fit <- gllvmTMB(
  value ~ 0 + response + phylo_latent(cluster, d = 1, vcv = K, unique = TRUE) +
    indep(0 + response | cluster),
  long, unit = "unit", response = "response", cluster = "cluster"
)
stopifnot(abs(as.numeric(logLik(wide_fit) - logLik(long_fit))) < 1e-5)
curve <- profile_phylo_signal(long_fit, trait_idx = 3, n_grid = 5, conf_level = 0.80)
print(curve)
print(attr(curve, "refit_bounds"))
figure <- plot(curve)
ggplot2::ggsave("phylogenetic-profile-r.png", figure, width = 7, height = 4.5)
plot(curve, interval = FALSE)
```

```julia
using GLLVModels, DelimitedFiles

raw, _ = readdlm("phylo-signal-profile.csv", ',', Any; header = true)
long = (; unit = String.(raw[:, 1]), response = String.(raw[:, 2]),
          cluster = String.(raw[:, 3]), value = Float64.(raw[:, 4]))
i = findall(==("first"), long.response)
by_cell = Dict(zip(zip(long.unit, long.response), long.value))
wide = (; unit = long.unit[i], cluster = long.cluster[i],
          first = [by_cell[(u, "first")] for u in long.unit[i]],
          second = [by_cell[(u, "second")] for u in long.unit[i]],
          third = [by_cell[(u, "third")] for u in long.unit[i]])
kernel_labels = sort(unique(long.cluster))
k = eachindex(kernel_labels)
K = [0.72^abs(i - j) for i in k, j in k]
wide_fit = gllvm(
    :(responses(first, second, third) ~ 1 + phylo_latent(cluster, d = 1, vcv = K, unique = true) +
      indep(1 | cluster)),
    wide; unit = :unit, kernel_env = (; K), kernel_labels, g_tol = 1e-6,
)
long_fit = gllvm(
    :(value ~ 0 + response + phylo_latent(cluster, d = 1, vcv = K, unique = true) +
      indep(0 + response | cluster)),
    long; unit = :unit, response = :response, kernel_env = (; K), kernel_labels,
    g_tol = 1e-6,
)
@assert isapprox(loglikelihood(wide_fit), loglikelihood(long_fit); atol = 1e-5, rtol = 0)
curve = profile_phylo_signal(long_fit; trait_idx = 3, n_grid = 5, conf_level = 0.80)
display(curve.delta_deviance)
display(curve.refit_bounds)
figure = GLLVModels.plot(curve)
open("phylogenetic-profile-julia.svg", "w") do io
    show(io, MIME"image/svg+xml"(), figure)
end
display(GLLVModels.plot(curve; interval = false))
```

Julia reoptimizes at the grid coordinates. R interpolates the signed-root
deviance of its adaptive profile onto those coordinates, so the sampled
objectives and limits can differ slightly. Use the profile's own
`estimate` with its bounds. `extract_phylo_signal` reports the total
phylogenetic share, which includes the loading covariance.

The figure draws the sampled curve, the fitted share and the
likelihood-ratio cutoff. Its interval markers use the stored refitted
endpoints, including the upper endpoint beyond the last sampled
coordinate in this example. Use `interval = FALSE` in R or
`interval = false` in Julia to keep the curve and hide the bounds.

### [Separate residual variance components](@id paired-residual-split)

Use the same complete wide Gaussian table as above. This fit puts an
independent diagonal at the unit tier. The residual report contains no
observation-level variance for this design.

```r
fit <- gllvmTMB(
  responses(c, a, b) ~ 1 + latent(1 | id, d = 1, unique = TRUE),
  data, unit = "id", control = gllvmTMBcontrol(se = FALSE)
)
split <- extract_residual_split(fit)
```

```julia
using GLLVModels

fit = gllvm(:(responses(c, a, b) ~ 1 + latent(1 | id, d = 1, unique = true)),
            data; unit = :id)
split = extract_residual_split(fit; rule = :gllvmtmb)
```

The long formula fits the same independent unit diagonal. In Julia,
`pervar = true` adds the diagonal and `keep_data = true` retains the
labels. The fixed observation SD matches the convention of the wide
formula. Compare results by the reported response labels.

```r
stacked <- stack(data[c("c", "a", "b")])
long_data <- data.frame(
  unit = rep(data$id, times = 3L), response = stacked$ind, value = stacked$values
)
fit_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = TRUE),
  long_data, response = "response", unit = "unit", control = gllvmTMBcontrol(se = FALSE)
)
split_long <- extract_residual_split(fit_long)
```

```julia
using Statistics

long_data = (
    unit = repeat(data.id, 3),
    response = repeat(["c", "a", "b"]; inner = length(data.id)),
    value = vcat(data.c, data.a, data.b),
)
fixed_residual_sd = max(1e-3 * std(long_data.value), 1e-6)
fit_long = gllvm(
    @formula(value ~ 1), long_data; unit = :unit, response = :response,
    K = 1, pervar = true, fixed_residual_sd, keep_data = true,
)
split_long = extract_residual_split(fit_long; rule = :gllvmtmb)
```

Both reports put the response labels in the first column, named `trait`
for compatibility. The other columns give implicit distribution or link
variance (`sigma2_d`), the observation-level diagonal (`sigma2_e`), and
their sum. For grouped binomial, the fitted link determines `sigma2_d`.
For ordinary log-link Poisson, pass the original response-by-unit grid
as `y` so Julia can compute it from the conditional fitted means.

For a Gaussian `TwoLevelFit` with one measurement per response and
occasion, the within-unit diagonal is already part of the W covariance
and also appears in `sigma2_e`. The named `extract_Omega` report counts
that diagonal once in the selected W tier. Pass `response_names` with
`rule = :gllvmtmb` for named output. The native residual split uses
integer response indices. Pinned R also handles multiple measurements
in the same response–occasion cell and treats the occasion diagonal
separately from observation error. The Julia comparison here covers one
measurement per cell.

### [Report communality and repeatability](@id bridge-derived-variance)

Communality is the share of a response's variance at one tier attributable to
the shared latent axes. In this wide Gaussian example, the fitted total also
includes a separate diagonal variance for each response.

```r
wide_fit <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = TRUE),
  data = measurements, unit = "id"
)
communalities <- extract_communality(wide_fit)
```

```julia
wide_fit = gllvm(
    :(responses(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = true)),
    measurements; unit = :id,
)
communalities = extract_communality(wide_fit)
```

For long input, use the matching `long_fit` from the
[unit-by-response example](#unit-effect-sd), with the same four
responses as `measurements`. Both layouts divide the shared
loading variance by the full fitted unit variance of each response.
The long Julia `pervar` fitter requires at least one latent axis.

```r
communalities_long <- extract_communality(long_fit)
```

```julia
communalities_long = extract_communality(long_fit)
```

For the grouped Beta fit, supply `y = Y` and the response names in Julia.
Use `link_residual = :none` to compare only the loading-scale parts. The
point comparison here uses native R/TMB, which averages fitted means over the
whole retained grid, including cells masked from the likelihood. The pinned R
communality method refuses fits made through its Julia engine.

For repeated Gaussian measurements, ICC divides the between-unit variance
by the sum of the between-unit, within-unit and estimated observation
variances. Here `readings` has columns `value`, `response`, `site`, and
`site_rec`. Several measurements share each `site_rec` within a site.

```r
repeated <- gllvmTMB(
  value ~ 0 + response + indep(0 + response | site) +
    indep(0 + response | site_rec),
  data = readings, response = "response", unit = "site", unit_obs = "site_rec"
)
icc <- extract_ICC_site(repeated)
wald <- extract_repeatability(repeated, method = "wald", level = 0.95)
```

```julia
terms = [GroupingTerm(:unit; mode = :indep),
         GroupingTerm(:unit_obs; mode = :indep)]
repeated = gllvm(
    @formula(value ~ 1), Y, (; site, site_rec);
    grouping = terms, unit = :site, unit_obs = :site_rec,
)
icc = extract_ICC_site(repeated; response_names)
wald = extract_repeatability(repeated; response_names, method = :wald, level = 0.95)
```

In Julia, the columns of `Y` are measurement events, with responses as rows.
The vectors `site` and `site_rec` give the grouping labels for each column.
Use identifiers for `site_rec` that are unique across sites. The Wald
intervals use the log-odds scale before returning the bounds on the
repeatability scale.

### [Preview fixed-effect priors before fitting](@id fixed-prior-preview)

The preview uses exact coefficient names and computes normal prior SDs from
the selected link and scales. For this example, `x` is already centered and
scaled to SD 0.5. The response `b` gets an intercept prior, and the shared
slope gets its own prior. Omitting a prior row leaves that coefficient
unpenalized.

```r
priors <- fixed_effect_priors(
  "logit", intercepts = "responseb", slopes = "x",
  standardized = TRUE, intercept_scale = 0.65, slope_scale = 0.38,
  additional_variance = 0.5
)
fit <- gllvmTMB(
  value ~ 0 + response + x, data = observations,
  response = "response", unit = "unit", family = binomial("logit"),
  control = gllvmTMBcontrol(
    fixed_effect_priors = priors,
    optArgs = list(control = list(rel.tol = 1e-11, x.tol = 1e-8))
  )
)
```

```julia
priors = fixed_effect_priors(
    "logit"; intercepts = "responseb", slopes = "x",
    standardized = true, intercept_scale = 0.65, slope_scale = 0.38,
    additional_variance = 0.5, rule = :gllvmtmb,
)
fit = gllvm(
    @formula(value ~ 1 + x), Y, (; x);
    family = Binomial(), K = 0, response_names = ["responsea", "responseb", "responsec"],
    control = gllvmTMBcontrol(fixed_effect_priors = priors), g_tol = 1e-8,
)
```

The columns of Julia's `Y` are units and its rows are responses. Set
`response_names` to the intercept names used by the preview. The explicit
Julia rule uses pinned R's input checks, including rejection of Boolean
scale values and scales that cannot produce a finite positive precision.
The preview returns the same coefficient, mean, and SD columns with either
Julia rule. The R fit uses native TMB, which admits these priors.

### [Reuse R coefficient names in a Julia prior table](@id fixed-prior-factor-aliases)

Both examples use long `observations` with one row per `response` and
`unit`. The columns `habitat` and `x` repeat across responses within a unit.
The habitat levels are `open`, `dense canopy`, and `scrub`. Both models use
`open` as the reference level. The continuous predictor `x` is centered
and scaled to SD 0.5.

```r
observations$habitat <- factor(observations$habitat,
                               levels = c("open", "dense canopy", "scrub"))
prior <- fixed_effect_priors(
  "logit", slopes = c("habitatdense canopy", "habitatdense canopy:x", "habitatscrub:x"),
  standardized = TRUE, slope_scale = 0.85
)
fit <- gllvmTMB(
  value ~ 0 + response + habitat * x, data = observations,
  response = "response", unit = "unit", family = binomial(),
  control = gllvmTMBcontrol(
    fixed_effect_priors = prior, se = FALSE, n_init = 1L,
    optimizer = "optim", optArgs = list(method = "BFGS", control = list(reltol = 1e-14))
  )
)
```

```julia
using GLLVModels, Distributions
using StatsModels: DummyCoding

prior = fixed_effect_priors(
    "logit"; slopes = ["habitatdense canopy", "habitatdense canopy:x", "habitatscrub:x"],
    standardized = true, slope_scale = 0.85,
)
fit = gllvm(
    @formula(value ~ 1 + habitat * x), observations;
    response = :response, unit = :unit, family = Binomial(), K = 0,
    contrasts = Dict(:habitat => DummyCoding(base = "open")),
    control = gllvmTMBcontrol(fixed_effect_priors = prior, rule = :gllvmtmb),
    g_tol = 1e-8,
)
```

In Julia, the rule goes in `gllvmTMBcontrol` because it resolves the prior
against the fitted design. The default uses native names such as
`habitat: dense canopy & x`. An exact native name takes precedence over an
alias. An ambiguous alias requires the exact Julia name.

### [Fit a coefficient ridge from a prior table](@id fixed-prior-ridge)

On these long Gaussian data, give the intercept for response `b` a
zero-centered ridge with SD 0.65. The other two intercepts receive Normal
and Student-t priors. Use `sd = Inf` to disable a row. Its coefficient
name still has to identify a fitted target.

```r
prior <- data.frame(
  coefficient = c("responseb", "responsea", "responsec"),
  mean = c(0, -0.3, 0.15), sd = c(0.65, 1.2, 0.8),
  distribution = c("ridge", "normal", "student_t"),
  df = c(NA_real_, NA_real_, 5)
)
fit <- gllvmTMB(
  value ~ 0 + response, data = observations,
  response = "response", unit = "unit", family = gaussian(),
  control = gllvmTMBcontrol(
    fixed_effect_priors = prior, se = FALSE, n_init = 1L,
    optimizer = "optim", optArgs = list(method = "BFGS", control = list(reltol = 1e-14))
  )
)
```

```julia
using GLLVModels, Distributions

prior = (;
    coefficient = ["responseb", "responsea", "responsec"],
    mean = [0.0, -0.3, 0.15], sd = [0.65, 1.2, 0.8],
    distribution = ["ridge", "normal", "student_t"],
    df = [missing, missing, 5.0],
)
fit = gllvm(
    @formula(value ~ 1), observations;
    response = :response, unit = :unit, family = Normal(), K = 0,
    response_names = ["responsea", "responseb", "responsec"],
    control = gllvmTMBcontrol(fixed_effect_priors = prior, rule = :gllvmtmb),
    g_tol = 1e-8,
)
```

A ridge and a zero-centered Normal prior with the same SD give the same
fitted coefficients. The Normal adds its density constant to the minimized
objective. The reported likelihood in each fit is the data likelihood at
the penalized fit.

### [Put a prior on a named kernel SD](@id named-kernel-sd-prior)

The table `wide` has three Gaussian responses and one row per unit.
The same measurements are stacked in `long`, with one `value` per
unit and response. Both tables carry the kernel group label. Supply
the kernel `K` in `kernel_labels` order. With the observation SD
fixed at 0.18, put independent Gamma priors on the unique SDs for
responses `a` and `c` in the named kernel `oak`.

```r
prior <- data.frame(
  prior = c("gamma(0.2,2.6)", "gamma(0.32,3.8)"),
  class = "unique_variance", trait = c("a", "c"),
  kernel = "oak", scale = "natural_sd"
)
wide_fit <- gllvmTMB(
  responses(a, b, c) ~ 1 + kernel_latent(group, K = K, name = "oak", d = 1, unique = TRUE),
  data = wide, unit = "unit", cluster = "group", known_sigma_eps = 0.18,
  control = gllvmTMBcontrol(priors = prior, se = FALSE, n_init = 1L)
)
long_fit <- gllvmTMB(
  value ~ 0 + response + kernel_latent(group, K = K, name = "oak", d = 1, unique = TRUE),
  data = long, unit = "unit", response = "response", cluster = "group",
  known_sigma_eps = 0.18, control = gllvmTMBcontrol(priors = prior, se = FALSE, n_init = 1L)
)
training <- predict(long_fit)
```

```julia
using GLLVModels

prior = (; prior = ["gamma(0.2,2.6)", "gamma(0.32,3.8)"],
           class = fill("unique_variance", 2), trait = ["a", "c"],
           kernel = fill("oak", 2), scale = fill("natural_sd", 2))
control = gllvmTMBcontrol(priors = prior)
wide_fit = gllvm(
    :(responses(a, b, c) ~ 1 + kernel_latent(group, K, name = "oak", d = 1, unique = true)),
    wide; unit = :unit, kernel_env = (; K), kernel_labels, sigma_eps_fixed = 0.18, control,
)
long_fit = gllvm(
    :(value ~ 0 + response + kernel_latent(group, K, name = "oak", d = 1, unique = true)),
    long; unit = :unit, response = :response, kernel_env = (; K), kernel_labels,
    sigma_eps_fixed = 0.18, control,
)
training = predict(long_fit; format = :table)
```

Use `trait` in the prior table to name a fitted response. The Gamma
arguments are the mean and shape on the natural SD scale. The fit
reports the data likelihood, log prior and their sum as separate
quantities. In Julia this formula route uses complete data, a fixed
positive observation SD and a rank-one kernel with response-specific
unique variances.

#### Combine fixed-effect and kernel SD priors

Give both layouts the same unit-level covariate `x`. In addition
to the Gamma priors, put a Normal prior on the intercept for response
`a` and a Student-t prior on the shared `x` coefficient. The wide
formula lists response `a` second to illustrate selection by name.

```r
prior <- data.frame(
  prior = c("gamma(0.2,2.6)", "normal(-0.25,0.3)", "gamma(0.32,3.8)", "student_t(0.1,0.5,5)"),
  class = c("unique_variance", "fixef", "unique_variance", "fixef"),
  coef = c("", "traita", "", "x"), dpar = c("", "mu", "", "mu"),
  trait = c("a", "", "c", ""), kernel = c("oak", "", "oak", ""),
  scale = c("natural_sd", "link", "natural_sd", "link")
)
wide_fit <- gllvmTMB(
  responses(c, a, b) ~ 1 + shared(x) + kernel_latent(group, K = K, name = "oak", d = 1, unique = TRUE),
  data = wide, unit = "unit", cluster = "group", known_sigma_eps = 0.18,
  control = gllvmTMBcontrol(priors = prior, se = FALSE, n_init = 1L)
)
long_prior <- transform(prior, coef = c("", "responsea", "", "x"))
long_fit <- gllvmTMB(
  value ~ 0 + response + x + kernel_latent(group, K = K, name = "oak", d = 1, unique = TRUE),
  data = long, unit = "unit", response = "response", cluster = "group", known_sigma_eps = 0.18,
  control = gllvmTMBcontrol(priors = long_prior, se = FALSE, n_init = 1L)
)
```

```julia
prior = (;
    prior = ["gamma(0.2,2.6)", "normal(-0.25,0.3)", "gamma(0.32,3.8)", "student_t(0.1,0.5,5)"],
    class = ["unique_variance", "fixef", "unique_variance", "fixef"],
    coef = ["", "traita", "", "x"], dpar = ["", "mu", "", "mu"],
    trait = ["a", "", "c", ""], kernel = ["oak", "", "oak", ""],
    scale = ["natural_sd", "link", "natural_sd", "link"],
)
wide_fit = gllvm(
    :(responses(c, a, b) ~ 1 + shared(x) + kernel_latent(group, K, name = "oak", d = 1, unique = true)),
    wide; unit = :unit, kernel_env = (; K), kernel_labels, sigma_eps_fixed = 0.18,
    control = gllvmTMBcontrol(priors = prior),
)
long_prior = merge(prior, (; coef = ["", "responsea", "", "x"]))
long_fit = gllvm(
    :(value ~ 0 + response + x + kernel_latent(group, K, name = "oak", d = 1, unique = true)),
    long; unit = :unit, response = :response, kernel_env = (; K), kernel_labels,
    sigma_eps_fixed = 0.18, control = gllvmTMBcontrol(priors = long_prior),
)
```

For the intercept of response `a`, R's wide fit reports `traita`
and its long fit with `response = "response"` reports `responsea`.
Julia's control table accepts both spellings. An exact native Julia
coefficient name takes precedence.

#### Retain predictions for missing measurements

Use the same rank-one Gaussian kernel with a fixed observation SD.
Here `wide` and `long` contain the same missing response cells.
`"include"` returns conditional predictions for those cells.
`"drop"` returns predictions for measured cells. Both policies fit
the likelihood on measured cells.

```r
sd_prior <- data.frame(
  prior = c("gamma(0.2,2.6)", "gamma(0.32,3.8)"),
  class = "unique_variance", trait = c("a", "c"),
  kernel = "oak", scale = "natural_sd"
)
control <- gllvmTMBcontrol(priors = sd_prior, se = FALSE, n_init = 1L)
wide_fit <- gllvmTMB(
  responses(a, b, c) ~ 1 + kernel_latent(group, K = K, name = "oak", d = 1, unique = TRUE),
  data = wide, unit = "unit", cluster = "group", known_sigma_eps = 0.18,
  missing = miss_control(response = "include"), control = control
)
long_fit <- gllvmTMB(
  value ~ 0 + response + kernel_latent(group, K = K, name = "oak", d = 1, unique = TRUE),
  data = long, response = "response", unit = "unit", cluster = "group",
  known_sigma_eps = 0.18, missing = miss_control(response = "include"), control = control
)
training <- predict(long_fit)
```

```julia
sd_prior = (; prior = ["gamma(0.2,2.6)", "gamma(0.32,3.8)"],
              class = fill("unique_variance", 2), trait = ["a", "c"],
              kernel = fill("oak", 2), scale = fill("natural_sd", 2))
control = gllvmTMBcontrol(priors = sd_prior)
wide_fit = gllvm(
    :(responses(a, b, c) ~ 1 + kernel_latent(group, K, name = "oak", d = 1, unique = true)),
    wide; unit = :unit, kernel_env = (; K), kernel_labels, sigma_eps_fixed = 0.18,
    missing = miss_control(response = "include"), control,
)
long_fit = gllvm(
    :(value ~ 0 + response + kernel_latent(group, K, name = "oak", d = 1, unique = true)),
    long; response = :response, unit = :unit, kernel_env = (; K), kernel_labels,
    sigma_eps_fixed = 0.18, missing = miss_control(response = "include"), control,
)
training = predict(long_fit; format = :table)
```

The long input lists each unit and response pair, including rows with
missing `value`. For `"include"`, `nobs(fit)` counts measured responses
and the prediction table reports every original pair. A unit with all
responses missing can still receive predictions through its kernel
relationship to measured units.

### [Fit grouped binomial counts with a variational objective](@id fit-grouped-binomial-variational)

Use `cbind(successes, failures)` for a column pair in a wide
binomial formula. This example uses a table `counts` with one row
per unit and four pairs of count columns. Two response cells are
unmeasured, including one with only its failure count missing.

```r
va_counts <- gllvmTMB(
  responses(r1 = cbind(s1, f1), r2 = cbind(s2, f2),
            r3 = cbind(s3, f3), r4 = cbind(s4, f4)) ~
    1 + latent(1 | unit, d = 1, unique = FALSE),
  data = counts, unit = "unit", family = binomial(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
scores <- getLV(va_counts, se = TRUE)
```

```julia
using Distributions: Binomial

va_counts = gllvm(
    :(responses(r1 = cbind(s1, f1), r2 = cbind(s2, f2),
                r3 = cbind(s3, f3), r4 = cbind(s4, f4)) ~
      1 + latent(1 | unit, d = 1, unique = false)),
    counts; unit = :unit, family = Binomial(), integration = :va,
    missing = miss_control(response = "include"),
)
scores = getLV(va_counts; se = true)
```

In R, use a success and failure count on each long row. Under
the include policy, mark both components missing for a zero-trial
row to retain that position.

```r
counts_long <- do.call(rbind, lapply(seq_len(4L), function(j) {
  successes <- counts[[paste0("s", j)]]
  failures <- counts[[paste0("f", j)]]
  data.frame(unit = counts$unit, response = paste0("r", j), successes, failures)
}))
zero_trials <- which(counts_long$successes + counts_long$failures == 0L)
counts_long[zero_trials, c("successes", "failures")] <- NA_integer_
counts_long$response <- factor(counts_long$response, levels = paste0("r", 1:4))
va_counts_long <- gllvmTMB(
  cbind(successes, failures) ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
  data = counts_long, response = "response", unit = "unit", family = binomial(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
scores_long <- getLV(va_counts_long, se = TRUE)
```

For Julia, reshape the two measured count components together
from `counts_long`. This keeps the original trial total for each
unit and response.

```julia
units = sort(unique(counts_long.unit))
response_cols = ("r1", "r2", "r3", "r4")
cell_keys = zip(counts_long.unit, String.(counts_long.response))
pairs_by_cell = Dict(zip(cell_keys, zip(counts_long.successes, counts_long.failures)))
@assert length(pairs_by_cell) == length(counts_long.unit) ==
        length(units) * length(response_cols)
pairs = [pairs_by_cell[(id, response)] for id in units, response in response_cols]
counts_from_long = (;
    unit = units,
    (Symbol("s", j) => first.(pairs[:, j]) for j in eachindex(response_cols))...,
    (Symbol("f", j) => last.(pairs[:, j]) for j in eachindex(response_cols))...,
)
va_counts_long = gllvm(
    :(responses(r1 = cbind(s1, f1), r2 = cbind(s2, f2),
                r3 = cbind(s3, f3), r4 = cbind(s4, f4)) ~
      1 + latent(1 | unit, d = 1, unique = false)),
    counts_from_long; unit = :unit, family = Binomial(), integration = :va,
    missing = miss_control(response = "include"),
)
scores_long = getLV(va_counts_long; se = true)
```

The explicit include policy keeps unmeasured positions and zero-trial
pairs in the grid. Both engines report 480 positions through `nobs`
for this table. Julia reports 478 measured responses through
`summary(va_counts; format = :table).header.measured`. With the default
drop policy, wholly unmeasured units are removed and a remaining
incomplete grid is refused.

### [Fit two variational latent variables](@id fit-rank-two-binomial-variational)

Use one row per unit in `binary`, with six 0/1 response columns.
Set `d = 2` to fit two latent variables.

```r
va_two <- gllvmTMB(
  responses(r1, r2, r3, r4, r5, r6) ~ 1 + latent(1 | unit, d = 2, unique = FALSE),
  data = binary, unit = "unit", family = binomial(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
)
ordination <- extract_ordination(va_two)
posterior <- getLV(va_two, se = TRUE)
```

```julia
using Distributions: Binomial

va_two = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    binary; unit = :unit, family = Binomial(), integration = :va,
)
ordination = extract_ordination(va_two)
posterior = getLV(va_two; se = true)
```

In R, the same model can use one row per unit and response. Stack the
six columns from `binary` and use response-specific intercepts and
loadings in the formula.

```r
response_cols <- paste0("r", 1:6)
binary_long <- reshape(
  binary, varying = response_cols, idvar = "unit",
  timevar = "response", times = response_cols, v.names = "value",
  direction = "long"
)
binary_long$response <- factor(binary_long$response, levels = response_cols)

va_two_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE),
  data = binary_long, response = "response", unit = "unit", family = binomial(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
)
ordination_long <- extract_ordination(va_two_long)
posterior_long <- getLV(va_two_long, se = TRUE)
```

In Julia, start from a long table `binary_long` and reshape it by
unit and response before fitting the wide formula.

```julia
units = sort(unique(binary_long.unit))
response_cols = (:r1, :r2, :r3, :r4, :r5, :r6)
cell_keys = zip(binary_long.unit, Symbol.(binary_long.response))
cell_values = Dict(zip(cell_keys, binary_long.value))
@assert length(cell_values) == length(binary_long.value) ==
        length(units) * length(response_cols)
binary_from_long = (;
    unit = units,
    (name => [cell_values[(id, name)] for id in units] for name in response_cols)...,
)
va_two_long = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    binary_from_long; unit = :unit, family = Binomial(), integration = :va,
)
posterior_long = getLV(va_two_long; se = true)
ordination_long = extract_ordination(va_two_long)
```

The fit estimates covariance between the two latent scores for each
unit. `posterior.se` in Julia or `posterior$se` in R contains the square
roots of the posterior covariance diagonals. The estimates table
includes the strict lower Cholesky entry under `L_off`. For a
comparison independent of latent axis signs, use the product of
the loading matrix and its transpose. The same rank-two formula
also works with grouped counts and the explicit include policy.
The variational route admits at most two latent variables.

### [Fit Poisson responses with a variational objective](@id fit-poisson-variational)

Use a wide table `counts` with one row per unit and seven columns
of nonnegative counts. The example uses two latent variables and
retains missing response cells. A measured zero remains an observed
count. Julia evaluates the Poisson expected log density in closed form
within the variational fit.

```r
va_counts <- gllvmTMB(
  responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = FALSE),
  data = counts, unit = "unit", family = poisson(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
posterior <- getLV(va_counts, se = TRUE)
ordination <- extract_ordination(va_counts)
```

```julia
using Distributions: Poisson

va_counts = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    counts; unit = :unit, family = Poisson(), integration = :va,
    missing = miss_control(response = "include"),
)
posterior = getLV(va_counts; se = true)
ordination = extract_ordination(va_counts)
```

In R, the same fit can start from one row per unit and response. Keep
every pair in the table, including the rows with missing values.

```r
response_cols <- paste0("r", 1:7)
counts_long <- reshape(
  counts, varying = response_cols, idvar = "unit", timevar = "response",
  times = response_cols, v.names = "value", direction = "long"
)
counts_long$response <- factor(counts_long$response, levels = response_cols)
va_counts_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE),
  data = counts_long, response = "response", unit = "unit", family = poisson(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
posterior_long <- getLV(va_counts_long, se = TRUE)
```

In Julia, pivot the long table `counts_long` to one column per response
before fitting the same variational model. Keep units in the order you
want in the fitted output. Here they are sorted by ID.

```julia
units = sort(unique(counts_long.unit))
response_cols = (:r1, :r2, :r3, :r4, :r5, :r6, :r7)
keys_by_cell = zip(counts_long.unit, Symbol.(counts_long.response))
values_by_cell = Dict(zip(keys_by_cell, counts_long.value))
@assert length(values_by_cell) == length(counts_long.value) == length(units) * length(response_cols)
counts_from_long = (;
    unit = units,
    (name => [values_by_cell[(id, name)] for id in units] for name in response_cols)...,
)
va_counts_from_long = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    counts_from_long; unit = :unit, family = Poisson(), integration = :va,
    missing = miss_control(response = "include"),
)
posterior_from_long = getLV(va_counts_from_long; se = true)
```

The fit counts 1,050 grid positions and uses 1,041 measured values.
A fully unmeasured unit keeps the prior latent mean and SD under the
include policy. For an unweighted objective, omit `weights` or supply
one weight of 1 per input row. This variational route refuses nonunit
likelihood weights and offsets.

### [Fit Gaussian responses with a variational objective](@id fit-gaussian-variational)

Use a wide table `measurements` with one row per unit and six
continuous response columns. Each response has its own residual
variance. At rank two the complete Gaussian posterior is available
analytically, including when a unit has only some responses observed.

```r
va_gaussian <- gllvmTMB(
  responses(r1, r2, r3, r4, r5, r6) ~ 1 + latent(1 | unit, d = 2, unique = FALSE),
  data = measurements, unit = "unit", family = gaussian(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
posterior <- getLV(va_gaussian, se = TRUE)
ordination <- extract_ordination(va_gaussian)
```

```julia
va_gaussian = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    measurements; unit = :unit, integration = :va,
    missing = miss_control(response = "include"),
)
posterior = getLV(va_gaussian; se = true)
ordination = extract_ordination(va_gaussian)
```

In R, fit the same model from long data with one row per unit and
response. Keep rows with missing values so a wholly unmeasured
unit can still appear in the score report.

```r
response_cols <- paste0("r", 1:6)
measurements_long <- reshape(
  measurements, varying = response_cols, idvar = "unit", timevar = "response",
  times = response_cols, v.names = "value", direction = "long"
)
measurements_long$response <- factor(measurements_long$response, levels = response_cols)
va_gaussian_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE),
  data = measurements_long, response = "response", unit = "unit", family = gaussian(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
posterior_long <- getLV(va_gaussian_long, se = TRUE)
ordination_long <- extract_ordination(va_gaussian_long)
```

In Julia, reshape a long table named `measurements_long` using the
unit and response columns, then call the wide variational formula.
Include one row for each pair, with `missing` as the value for an
unmeasured cell. The reshape groups values by both keys, so the
original row order does not matter.

```julia
units = sort(unique(measurements_long.unit))
response_cols = (:r1, :r2, :r3, :r4, :r5, :r6)
cell_keys = zip(measurements_long.unit, Symbol.(measurements_long.response))
cell_values = Dict(zip(cell_keys, measurements_long.value))
@assert length(cell_values) == length(measurements_long.value) ==
        length(units) * length(response_cols)
measurements_from_long = (;
    unit = units,
    (name => [cell_values[(id, name)] for id in units] for name in response_cols)...,
)
va_gaussian_long = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    measurements_from_long; unit = :unit, integration = :va,
    missing = miss_control(response = "include"),
)
posterior_long = getLV(va_gaussian_long; se = true)
ordination_long = extract_ordination(va_gaussian_long)
```

With complete observations, posterior SD is constant across units.
Both engines refuse `se = true` in that case. In this example the
missing values yield different posterior SDs. A wholly unmeasured
unit retains the standard-normal prior under the include policy.
Julia requires the Ledermann bound for this variational Gaussian fit.
That bound is `(p - d)^2 >= p + d` for `p` responses and `d` axes.
The fitted residual log SDs are reported as `log_sigma` in the point
summary.

### [Read the variational summary](@id variational-summary-display)

Fit the [five Gaussian responses](assets/va-summary-gaussian.csv) with
one latent axis. R prints the variational summary. In Julia, request
`format = :text` to display the fixed intercepts and loading coordinates
at the chosen precision. Both reports label the fitted objective as an
evidence lower bound (ELBO). Julia reports its own optimizer verdict.

```r
library(gllvmTMB)
wide <- read.csv("va-summary-gaussian.csv")
fit <- gllvmTMB(
  responses(a, b, c, d, e) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  wide, unit = "unit", control = gllvmTMBcontrol(integration = "va", se = FALSE),
  silent = TRUE
)
report <- summary(fit)
report$call <- NULL
print(report, digits = 3)
```

```julia
using GLLVModels, DelimitedFiles
values, header = readdlm("va-summary-gaussian.csv", ',', Any; header = true)
wide = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(values))))
fit = gllvm(
    :(responses(a, b, c, d, e) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    wide; unit = :unit, integration = :va,
)
println(summary(fit; format = :text, digits = 3))
```

For an R long fit, stack the five measured columns and fit the
same one-axis model using the unit and response labels.

```r
response_cols <- c("a", "b", "c", "d", "e")
long <- reshape(
  wide, varying = response_cols, idvar = "unit", timevar = "response",
  times = response_cols, v.names = "value", direction = "long"
)
long$response <- factor(long$response, levels = response_cols)
fit_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
  long, response = "response", unit = "unit",
  control = gllvmTMBcontrol(integration = "va", se = FALSE),
  silent = TRUE
)
report_long <- summary(fit_long)
report_long$call <- NULL
print(report_long, digits = 3)
```

In Julia, reshape a long table named `long` before calling the
wide variational formula. The report uses the same precision.

```julia
units = sort(unique(long.unit))
response_cols = (:a, :b, :c, :d, :e)
cell_keys = zip(long.unit, Symbol.(long.response))
cell_values = Dict(zip(cell_keys, long.value))
@assert length(cell_values) == length(long.value) == length(units) * length(response_cols)
wide_from_long = (;
    unit = units,
    (name => [cell_values[(id, name)] for id in units] for name in response_cols)...,
)
fit_long = gllvm(
    :(responses(a, b, c, d, e) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    wide_from_long; unit = :unit, integration = :va,
)
println(summary(fit_long; format = :text, digits = 3))
```

The example suppresses the saved R call so the output starts with
the fitted report. The full estimate table, including response scales
and unit-level variational parameters, is available as
`summary(fit)$estimates` in R and
`summary(fit; format = :table).estimates` in Julia.

### [Report fixed-effect intervals from a variational fit](@id fit-va-wald)

Use either rank-two fit from [the Gaussian variational example](@ref fit-gaussian-variational).
Both packages report fixed-effect covariance with `vcov()` and default to
95% Wald intervals. Here the interval call selects two fitted coefficients
in the requested order at 90%.

```r
covariance <- vcov(va_gaussian)
intervals <- confint(va_gaussian, parm = c(3L, 1L), level = 0.90)
```

```julia
covariance = vcov(va_gaussian)
intervals = confint(va_gaussian; parm = [3, 1], level = 0.90)
```

Use `va_gaussian_long` to report the same uncertainty from the
long input recipe.

```r
covariance_long <- vcov(va_gaussian_long)
intervals_long <- confint(va_gaussian_long, parm = c(3L, 1L), level = 0.90)
```

```julia
covariance_long = vcov(va_gaussian_long)
intervals_long = confint(va_gaussian_long; parm = [3, 1], level = 0.90)
```

The R coefficient labels follow the fitted formula. In this example
the wide R label `traitr3` and the long R label `responser3` both
refer to the intercept for response `r3`. Both calls select response
`r3` before response `r1`.
Julia's `format = :report` option returns the matrix with its inference
metadata. The equal-tail Wald bounds use fixed-effect covariance profiled
over the nuisance parameters and the unit posteriors. They are uncalibrated.
Latent-score SDs describe a different quantity and are available through
`getLV(fit; se = true)` when that fit supports them.

Julia supports this fixed-effect calculation for converged wide,
intercept-only Gaussian, Lognormal, Poisson and binomial variational
fits on the documented routes. On a converged complete rank-one
Gamma variational fit, the same `vcov(fit)` and `confint(fit)`
calls also account for the fitted response-specific shapes.
For the checked rank-one and rank-two NB2 fits, these calls account for
each response's fitted size and use the measured cells when responses
are retained with missing values.
When selecting a coefficient more than once, R gives the repeated
row label a numeric suffix. Julia preserves the literal labels
and both interval rows. Julia reports an error if the profiled
information cannot provide a positive-definite covariance.

### [Fit Lognormal responses with a variational objective](@id fit-lognormal-variational)

Use a wide table `positive` with six strictly positive response
columns. The model uses a Gaussian conditional distribution for the
log responses. The ELBO includes the change-of-variable term for
the measured responses on their original scale.

```r
va_positive <- gllvmTMB(
  responses(r1, r2, r3, r4, r5, r6) ~ 1 + latent(1 | unit, d = 2, unique = FALSE),
  data = positive, unit = "unit", family = lognormal(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
posterior <- getLV(va_positive, se = TRUE)
ordination <- extract_ordination(va_positive)
```

```julia
va_positive = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    positive; unit = :unit, family = lognormal(), integration = :va,
    missing = miss_control(response = "include"),
)
posterior = getLV(va_positive; se = true)
ordination = extract_ordination(va_positive)
```

In long data, give the original measurements in `value` with one
row per unit and response. The Lognormal family takes the logs
during fitting.

```r
response_cols <- paste0("r", 1:6)
positive_long <- reshape(
  positive, varying = response_cols, idvar = "unit", timevar = "response",
  times = response_cols, v.names = "value", direction = "long"
)
positive_long$response <- factor(positive_long$response, levels = response_cols)
va_positive_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE),
  data = positive_long, response = "response", unit = "unit", family = lognormal(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
posterior_long <- getLV(va_positive_long, se = TRUE)
ordination_long <- extract_ordination(va_positive_long)
```

In Julia, reshape the long table `positive_long` for the wide
variational formula. Keep a row with `missing` for every
unmeasured cell.

```julia
units = sort(unique(positive_long.unit))
response_cols = (:r1, :r2, :r3, :r4, :r5, :r6)
cell_keys = zip(positive_long.unit, Symbol.(positive_long.response))
cell_values = Dict(zip(cell_keys, positive_long.value))
@assert length(cell_values) == length(positive_long.value) ==
        length(units) * length(response_cols)
positive_from_long = (;
    unit = units,
    (name => [cell_values[(id, name)] for id in units] for name in response_cols)...,
)
va_positive_long = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    positive_from_long; unit = :unit, family = lognormal(), integration = :va,
    missing = miss_control(response = "include"),
)
posterior_long = getLV(va_positive_long; se = true)
ordination_long = extract_ordination(va_positive_long)
```

The `log_sigma_lognormal` entries are log residual SDs for the
Gaussian model of the log responses. The same Ledermann bound
applies to its loading and variance decomposition. The conditional
posterior SD varies across units on this example because some
responses are missing.

### [Fit Gamma responses with separate variational shapes](@id fit-gamma-variational)

Use a wide table `positive` with seven strictly positive Gamma
response columns. The variational fit estimates a separate shape for
each response. At rank two it retains the full posterior covariance
of the unit scores.

```r
va_gamma <- gllvmTMB(
  responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = FALSE),
  data = positive, unit = "unit", family = Gamma(link = "log"),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
estimates <- summary(va_gamma)$estimates
shapes <- exp(estimates$estimate[estimates$parameter == "log_phi_gamma"])
posterior <- getLV(va_gamma, se = TRUE)
```

```julia
using Distributions: Gamma

va_gamma = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    positive; unit = :unit, family = Gamma(), integration = :va,
    missing = miss_control(response = "include"),
)
estimates = summary(va_gamma; format = :table).estimates
shapes = exp.(estimates.estimate[estimates.parameter .== "log_phi_gamma"])
posterior = getLV(va_gamma; se = true)
```

For long Gamma data, put one measurement in `value` for each unit
and response. Set the response levels to preserve the order of the
reported shapes.

```r
response_cols <- paste0("r", 1:7)
positive_long <- reshape(
  positive, varying = response_cols, idvar = "unit", timevar = "response",
  times = response_cols, v.names = "value", direction = "long"
)
positive_long$response <- factor(positive_long$response, levels = response_cols)
va_gamma_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE),
  data = positive_long, response = "response", unit = "unit", family = Gamma(link = "log"),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
posterior_long <- getLV(va_gamma_long, se = TRUE)
ordination_long <- extract_ordination(va_gamma_long)
estimates_long <- summary(va_gamma_long)$estimates
shapes_long <- exp(estimates_long$estimate[estimates_long$parameter == "log_phi_gamma"])
```

In Julia, reshape your long table `positive_long` by its unit and
response keys, then fit the same Gamma formula. Keep one row with
`missing` for each unmeasured cell.

```julia
units = sort(unique(positive_long.unit))
response_cols = (:r1, :r2, :r3, :r4, :r5, :r6, :r7)
cell_keys = zip(positive_long.unit, Symbol.(positive_long.response))
cell_values = Dict(zip(cell_keys, positive_long.value))
@assert length(cell_values) == length(positive_long.value) ==
        length(units) * length(response_cols)
positive_from_long = (;
    unit = units,
    (name => [cell_values[(id, name)] for id in units] for name in response_cols)...,
)
va_gamma_long = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    positive_from_long; unit = :unit, family = Gamma(), integration = :va,
    missing = miss_control(response = "include"),
)
posterior_long = getLV(va_gamma_long; se = true)
ordination_long = extract_ordination(va_gamma_long)
estimates_long = summary(va_gamma_long; format = :table).estimates
shapes_long = exp.(estimates_long.estimate[estimates_long.parameter .== "log_phi_gamma"])
```

The shape values are in the order of the response columns in the
formula. The Gamma log link models the conditional mean. The include
policy keeps unmeasured positions and leaves a wholly unmeasured
unit at the standard-normal prior. Ordinary Julia likelihood
fitting keeps its existing Gamma defaults.

### [Fit NB2 counts with separate variational sizes](@id fit-nb2-variational)

Use a wide table `counts` with nonnegative counts in seven response
columns. Select the NB2 log-link family with `nbinom2()`. The
variational fit estimates a separate size for each response. Both R
fits use the same explicit optimizer tolerances for the layout comparison.

```r
va_nb2 <- gllvmTMB(
  responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = FALSE),
  data = counts, unit = "unit", family = nbinom2(),
  control = gllvmTMBcontrol(
    integration = "va", se = FALSE, warn_runaway = FALSE, optimizer = "nlminb",
    optArgs = list(control = list(rel.tol = 1e-14, x.tol = 1e-10))
  ),
  missing = miss_control(response = "include")
)
estimates <- summary(va_nb2)$estimates
sizes <- exp(estimates$estimate[estimates$parameter == "log_phi_nbinom2"])
posterior <- getLV(va_nb2, se = TRUE)
```

```julia
va_nb2 = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    counts; unit = :unit, family = nbinom2(), integration = :va,
    missing = miss_control(response = "include"),
)
estimates = summary(va_nb2; format = :table).estimates
sizes = exp.(estimates.estimate[estimates.parameter .== "log_phi_nbinom2"])
posterior = getLV(va_nb2; se = true)
```

The long NB2 formula keeps the seven count series separate. Keep
observed zeros in `value`, and use `NA` for unmeasured cells.

```r
response_cols <- paste0("r", 1:7)
counts_long <- reshape(
  counts, varying = response_cols, idvar = "unit", timevar = "response",
  times = response_cols, v.names = "value", direction = "long"
)
counts_long$response <- factor(counts_long$response, levels = response_cols)
va_nb2_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE),
  data = counts_long, response = "response", unit = "unit", family = nbinom2(),
  control = gllvmTMBcontrol(
    integration = "va", se = FALSE, warn_runaway = FALSE, optimizer = "nlminb",
    optArgs = list(control = list(rel.tol = 1e-14, x.tol = 1e-10))
  ),
  missing = miss_control(response = "include")
)
posterior_long <- getLV(va_nb2_long, se = TRUE)
ordination_long <- extract_ordination(va_nb2_long)
estimates_long <- summary(va_nb2_long)$estimates
sizes_long <- exp(estimates_long$estimate[estimates_long$parameter == "log_phi_nbinom2"])
```

In Julia, build the response columns from your long table
`counts_long`. The reshape preserves the difference between measured
zeros and missing counts.

```julia
units = sort(unique(counts_long.unit))
response_cols = (:r1, :r2, :r3, :r4, :r5, :r6, :r7)
cell_keys = zip(counts_long.unit, Symbol.(counts_long.response))
cell_values = Dict(zip(cell_keys, counts_long.value))
@assert length(cell_values) == length(counts_long.value) ==
        length(units) * length(response_cols)
counts_from_long = (;
    unit = units,
    (name => [cell_values[(id, name)] for id in units] for name in response_cols)...,
)
va_nb2_long = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    counts_from_long; unit = :unit, family = nbinom2(), integration = :va,
    missing = miss_control(response = "include"),
)
posterior_long = getLV(va_nb2_long; se = true)
ordination_long = extract_ordination(va_nb2_long)
estimates_long = summary(va_nb2_long; format = :table).estimates
sizes_long = exp.(estimates_long.estimate[estimates_long.parameter .== "log_phi_nbinom2"])
```

The sizes follow the formula's response order. For conditional mean
`μ` and size `r`, the NB2 variance is `μ + μ^2 / r`. Measured zeros
enter the fit. Missing responses keep their positions, and an
entirely unmeasured unit has standard-normal scores. Julia's existing
`fit_nb_gllvm_va` fits one shared size.

### [Fit Beta proportions with separate variational precisions](@id fit-beta-variational)

Use a wide table `proportions` with seven response columns whose
measured values are strictly between zero and one. The variational
fit estimates a separate precision for each response and uses a
logit link for the conditional mean.

```r
va_beta <- gllvmTMB(
  responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = FALSE),
  data = proportions, unit = "unit", family = Beta(link = "logit"),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
estimates <- summary(va_beta)$estimates
precisions <- exp(estimates$estimate[estimates$parameter == "log_phi_beta"])
posterior <- getLV(va_beta, se = TRUE)
```

```julia
va_beta = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    proportions; unit = :unit, family = GLLVModels.Beta(), integration = :va,
    missing = miss_control(response = "include"),
)
estimates = summary(va_beta; format = :table).estimates
precisions = exp.(estimates.estimate[estimates.parameter .== "log_phi_beta"])
posterior = getLV(va_beta; se = true)
```

For a long Beta table, use one proportion per unit and response.
Keep the response levels in the order you want to read the precisions.

```r
response_cols <- paste0("r", 1:7)
proportions_long <- reshape(
  proportions, varying = response_cols, idvar = "unit", timevar = "response",
  times = response_cols, v.names = "value", direction = "long"
)
proportions_long$response <- factor(proportions_long$response, levels = response_cols)
va_beta_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE),
  data = proportions_long, response = "response", unit = "unit", family = Beta(link = "logit"),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
posterior_long <- getLV(va_beta_long, se = TRUE)
ordination_long <- extract_ordination(va_beta_long)
estimates_long <- summary(va_beta_long)$estimates
precisions_long <- exp(estimates_long$estimate[estimates_long$parameter == "log_phi_beta"])
```

In Julia, reshape the long table `proportions_long` using the unit and
response keys. Include an explicit `missing` value for any unmeasured cell.

```julia
units = sort(unique(proportions_long.unit))
response_cols = (:r1, :r2, :r3, :r4, :r5, :r6, :r7)
cell_keys = zip(proportions_long.unit, Symbol.(proportions_long.response))
cell_values = Dict(zip(cell_keys, proportions_long.value))
@assert length(cell_values) == length(proportions_long.value) ==
        length(units) * length(response_cols)
proportions_from_long = (;
    unit = units,
    (name => [cell_values[(id, name)] for id in units] for name in response_cols)...,
)
va_beta_long = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    proportions_from_long; unit = :unit, family = GLLVModels.Beta(), integration = :va,
    missing = miss_control(response = "include"),
)
posterior_long = getLV(va_beta_long; se = true)
ordination_long = extract_ordination(va_beta_long)
estimates_long = summary(va_beta_long; format = :table).estimates
precisions_long = exp.(estimates_long.estimate[estimates_long.parameter .== "log_phi_beta"])
```

The precisions follow the response order in the formula. For a
conditional mean `μ` and precision `ϕ`, the response variance is
`μ (1 - μ) / (1 + ϕ)`. The score posterior remains at its prior
for an entirely unmeasured unit. Julia's low-level
`fit_beta_gllvm_va` fits one shared precision.

### [Fit grouped beta-binomial trials with separate variational precisions](@id fit-betabinomial-variational)

In `trials`, use `s1` and `f1` for successes and failures of the
first response, and follow the same pattern for the other
responses. The fourth response shows the equivalent expression
when the table records its trial total `t4`.

```r
va_bb <- gllvmTMB(
  responses(r1 = cbind(s1, f1), r2 = cbind(s2, f2), r3 = cbind(s3, f3),
            r4 = cbind(s4, t4 - s4), r5 = cbind(s5, f5), r6 = cbind(s6, f6),
            r7 = cbind(s7, f7)) ~ 1 + latent(1 | unit, d = 2, unique = FALSE),
  data = trials, unit = "unit", family = betabinomial(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
estimates <- summary(va_bb)$estimates
precisions <- exp(estimates$estimate[estimates$parameter == "log_phi_betabinom"])
posterior <- getLV(va_bb, se = TRUE)
```

```julia
va_bb = gllvm(
    :(responses(r1 = cbind(s1, f1), r2 = cbind(s2, f2), r3 = cbind(s3, f3),
                r4 = cbind(s4, t4 - s4), r5 = cbind(s5, f5), r6 = cbind(s6, f6),
                r7 = cbind(s7, f7)) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    trials; unit = :unit, family = betabinomial(), integration = :va,
    missing = miss_control(response = "include"),
)
estimates = summary(va_bb; format = :table).estimates
precisions = exp.(estimates.estimate[estimates.parameter .== "log_phi_betabinom"])
posterior = getLV(va_bb; se = true)
```

In long data, keep a success count and a failure count for every
unit and response. Use both columns in the response formula.
For the R long fit, mark a zero-trial row as missing in both
columns. The include policy keeps its position.

```r
trials_long <- do.call(rbind, lapply(seq_len(7L), function(j) {
  successes <- trials[[paste0("s", j)]]
  failures <- if (j == 4L) trials$t4 - successes else trials[[paste0("f", j)]]
  data.frame(unit = trials$unit, response = paste0("r", j), successes, failures)
}))
zero_trials <- which(trials_long$successes + trials_long$failures == 0L)
trials_long[zero_trials, c("successes", "failures")] <- NA_integer_
trials_long$response <- factor(trials_long$response, levels = paste0("r", 1:7))
va_bb_long <- gllvmTMB(
  cbind(successes, failures) ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE),
  data = trials_long, response = "response", unit = "unit", family = betabinomial(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
posterior_long <- getLV(va_bb_long, se = TRUE)
ordination_long <- extract_ordination(va_bb_long)
estimates_long <- summary(va_bb_long)$estimates
precisions_long <- exp(estimates_long$estimate[estimates_long$parameter == "log_phi_betabinom"])
```

In Julia, reshape the two count columns in `trials_long` together.
The fourth response below reconstructs its trial total from those two
counts before using the same formula as the wide example.

```julia
units = sort(unique(trials_long.unit))
response_cols = ("r1", "r2", "r3", "r4", "r5", "r6", "r7")
keys_by_cell = zip(trials_long.unit, String.(trials_long.response))
counts_by_cell = Dict(zip(keys_by_cell, zip(trials_long.successes, trials_long.failures)))
@assert length(counts_by_cell) == length(trials_long.unit) ==
        length(units) * length(response_cols)
grouped_counts = [counts_by_cell[(id, response)] for id in units, response in response_cols]
success_columns = (Symbol("s", j) => first.(grouped_counts[:, j]) for j in 1:7)
failure_columns = (Symbol("f", j) => last.(grouped_counts[:, j]) for j in 1:7 if j != 4)
trials_from_long = (;
    unit = units, success_columns..., failure_columns...,
    t4 = first.(grouped_counts[:, 4]) .+ last.(grouped_counts[:, 4]),
)
va_bb_long = gllvm(
    :(responses(r1 = cbind(s1, f1), r2 = cbind(s2, f2), r3 = cbind(s3, f3),
                r4 = cbind(s4, t4 - s4), r5 = cbind(s5, f5), r6 = cbind(s6, f6),
                r7 = cbind(s7, f7)) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    trials_from_long; unit = :unit, family = betabinomial(), integration = :va,
    missing = miss_control(response = "include"),
)
posterior_long = getLV(va_bb_long; se = true)
ordination_long = extract_ordination(va_bb_long)
estimates_long = summary(va_bb_long; format = :table).estimates
precisions_long = exp.(estimates_long.estimate[estimates_long.parameter .== "log_phi_betabinom"])
```

Zero successes in a measured trial group contribute to the fit.
Zero-trial and missing groups keep their positions under the include
policy. The fitted precisions follow the response order. A response
observed only in single trials provides no information about its
precision. The fit keeps log precision 1 for that response.

### [Fit zero-truncated Poisson counts by variational approximation](@id fit-truncated-poisson-variational)

In `positive_counts`, all measured counts are strictly positive.
The log link models the underlying Poisson rate before conditioning
on a positive count. Both examples fit two latent variables.

```r
va_tp <- gllvmTMB(
  responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = FALSE),
  data = positive_counts, unit = "unit", family = truncated_poisson(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
bound <- summary(va_tp)$header$elbo
posterior <- getLV(va_tp, se = TRUE)
```

```julia
va_tp = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    positive_counts; unit = :unit, family = truncated_poisson(), integration = :va,
    missing = miss_control(response = "include"),
)
bound = summary(va_tp; format = :table).header.elbo
posterior = getLV(va_tp; se = true)
```

In R, keep the same positive counts in a single `value` column
with explicit unit and response labels.

```r
response_cols <- paste0("r", 1:7)
positive_counts_long <- reshape(
  positive_counts, varying = response_cols, idvar = "unit", timevar = "response",
  times = response_cols, v.names = "value", direction = "long"
)
positive_counts_long$response <- factor(positive_counts_long$response, levels = response_cols)
va_tp_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE),
  data = positive_counts_long, response = "response", unit = "unit", family = truncated_poisson(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
posterior_long <- getLV(va_tp_long, se = TRUE)
ordination_long <- extract_ordination(va_tp_long)
bound_long <- summary(va_tp_long)$header$elbo
```

In Julia, reshape long input named `positive_counts_long` before
using the wide variational formula. Keep explicit missing values
for unmeasured unit-response pairs.

```julia
units = sort(unique(positive_counts_long.unit))
response_cols = (:r1, :r2, :r3, :r4, :r5, :r6, :r7)
cell_keys = zip(positive_counts_long.unit, Symbol.(positive_counts_long.response))
cell_values = Dict(zip(cell_keys, positive_counts_long.value))
@assert length(cell_values) == length(positive_counts_long.value) ==
        length(units) * length(response_cols)
positive_counts_from_long = (;
    unit = units,
    (name => [cell_values[(id, name)] for id in units] for name in response_cols)...,
)
va_tp_long = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    positive_counts_from_long; unit = :unit, family = truncated_poisson(), integration = :va,
    missing = miss_control(response = "include"),
)
posterior_long = getLV(va_tp_long; se = true)
ordination_long = extract_ordination(va_tp_long)
bound_long = summary(va_tp_long; format = :table).header.elbo
```

The variational objective is the evidence lower bound. This family
has no dispersion parameter. Counts of one enter the fit, and zero
counts are refused. The include policy leaves an entirely
unmeasured unit's posterior at the standard-normal prior.
For both variational examples, Julia labels its default score rows
with the training unit IDs. Use `extract_ordination(fit; format = :r_matrix)`
to read the positional labels used by the pinned R fit.

### [Fit zero-truncated NB2 with separate variational sizes](@id fit-truncated-nb2-variational)

All measured counts in `positive_counts` must be positive integers.
Use `truncated_nbinom2()` for a negative-binomial model conditioned
on a positive count. The log link models the underlying NB2 mean.
The variational fit estimates one size for each response.

```r
va_tnb <- gllvmTMB(
  responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = FALSE),
  data = positive_counts, unit = "unit", family = truncated_nbinom2(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
estimates <- summary(va_tnb)$estimates
sizes <- exp(estimates$estimate[estimates$parameter == "log_phi_truncnb2"])
posterior <- getLV(va_tnb, se = TRUE)
```

```julia
va_tnb = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    positive_counts; unit = :unit, family = truncated_nbinom2(), integration = :va,
    missing = miss_control(response = "include"),
)
estimates = summary(va_tnb; format = :table).estimates
sizes = exp.(estimates.estimate[estimates.parameter .== "log_phi_truncnb2"])
posterior = getLV(va_tnb; se = true)
```

In R, keep the same positive counts in a single `value` column
with explicit unit and response labels.

```r
response_cols <- paste0("r", 1:7)
positive_counts_long <- reshape(
  positive_counts, varying = response_cols, idvar = "unit", timevar = "response",
  times = response_cols, v.names = "value", direction = "long"
)
positive_counts_long$response <- factor(positive_counts_long$response, levels = response_cols)
va_tnb_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE),
  data = positive_counts_long, response = "response", unit = "unit", family = truncated_nbinom2(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
posterior_long <- getLV(va_tnb_long, se = TRUE)
ordination_long <- extract_ordination(va_tnb_long)
estimates_long <- summary(va_tnb_long)$estimates
sizes_long <- exp(estimates_long$estimate[estimates_long$parameter == "log_phi_truncnb2"])
```

In Julia, reshape long input named `positive_counts_long` before
using the wide variational formula. Keep explicit missing values
for unmeasured unit-response pairs.

```julia
units = sort(unique(positive_counts_long.unit))
response_cols = (:r1, :r2, :r3, :r4, :r5, :r6, :r7)
cell_keys = zip(positive_counts_long.unit, Symbol.(positive_counts_long.response))
cell_values = Dict(zip(cell_keys, positive_counts_long.value))
@assert length(cell_values) == length(positive_counts_long.value) ==
        length(units) * length(response_cols)
positive_counts_from_long = (;
    unit = units,
    (name => [cell_values[(id, name)] for id in units] for name in response_cols)...,
)
va_tnb_long = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    positive_counts_from_long; unit = :unit, family = truncated_nbinom2(), integration = :va,
    missing = miss_control(response = "include"),
)
posterior_long = getLV(va_tnb_long; se = true)
ordination_long = extract_ordination(va_tnb_long)
estimates_long = summary(va_tnb_long; format = :table).estimates
sizes_long = exp.(estimates_long.estimate[estimates_long.parameter .== "log_phi_truncnb2"])
```

The sizes follow the formula's response order. Counts of one enter
the objective. The include policy retains missing positions and the
prior score distribution for an entirely unmeasured unit. Large
sizes approach the zero-truncated Poisson model, so the objective
can agree closely even when the fitted sizes differ.

### [Fit Student-t responses with estimated or fixed degrees of freedom](@id fit-student-variational)

In `continuous`, use seven real-valued response columns. The
Student-t identity link models the conditional mean. The
variational fit estimates a separate scale for each response.
Omit `df` to estimate each response's degrees of freedom, or
supply one value greater than one to fix it for all responses.

```r
formula <- responses(r1, r2, r3, r4, r5, r6, r7) ~
  1 + latent(1 | unit, d = 2, unique = FALSE)
control <- gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
policy <- miss_control(response = "include")
va_student <- gllvmTMB(formula, data = continuous, unit = "unit",
                      family = student(), control = control, missing = policy)
va_fixed <- gllvmTMB(formula, data = continuous, unit = "unit",
                     family = student(df = 4.5), control = control, missing = policy)
estimates <- summary(va_student)$estimates
df <- 1 + exp(estimates$estimate[estimates$parameter == "log_df_student"])
fixed_scales <- with(summary(va_fixed)$estimates, exp(estimate[parameter == "log_sigma_student"]))
posterior <- getLV(va_student, se = TRUE)
```

```julia
formula = :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false))
policy = miss_control(response = "include")
va_student = gllvm(formula, continuous; unit = :unit, family = student(),
                   integration = :va, missing = policy)
va_fixed = gllvm(formula, continuous; unit = :unit, family = student(df = 4.5),
                 integration = :va, missing = policy)
estimates = summary(va_student; format = :table).estimates
df = 1 .+ exp.(estimates.estimate[estimates.parameter .== "log_df_student"])
fixed = summary(va_fixed; format = :table).estimates
fixed_scales = exp.(fixed.estimate[fixed.parameter .== "log_sigma_student"])
posterior = getLV(va_student; se = true)
```

Use the same measured values in a long R table. The two long
fits use the same family settings as the wide fits.

```r
response_cols <- paste0("r", 1:7)
continuous_long <- reshape(
  continuous, varying = response_cols, idvar = "unit", timevar = "response",
  times = response_cols, v.names = "value", direction = "long"
)
continuous_long$response <- factor(continuous_long$response, levels = response_cols)
formula_long <- value ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE)
va_student_long <- gllvmTMB(
  formula_long, data = continuous_long, response = "response", unit = "unit",
  family = student(), control = control, missing = policy
)
va_fixed_long <- gllvmTMB(
  formula_long, data = continuous_long, response = "response", unit = "unit",
  family = student(df = 4.5), control = control, missing = policy
)
posterior_long <- getLV(va_student_long, se = TRUE)
```

In Julia, reshape your long table `continuous_long` by
unit and response, then use the wide formula defined above. Keep
an explicit missing value for unmeasured cells.

```julia
units = sort(unique(continuous_long.unit))
response_cols = (:r1, :r2, :r3, :r4, :r5, :r6, :r7)
cell_keys = zip(continuous_long.unit, Symbol.(continuous_long.response))
cell_values = Dict(zip(cell_keys, continuous_long.value))
@assert length(cell_values) == length(continuous_long.value) ==
        length(units) * length(response_cols)
continuous_from_long = (;
    unit = units,
    (name => [cell_values[(id, name)] for id in units] for name in response_cols)...,
)
va_student_long = gllvm(formula, continuous_from_long; unit = :unit, family = student(),
                        integration = :va, missing = policy)
va_fixed_long = gllvm(formula, continuous_from_long; unit = :unit, family = student(df = 4.5),
                      integration = :va, missing = policy)
posterior_long = getLV(va_student_long; se = true)
```

The table reports the fitted log scales and, when estimated,
`log(df - 1)` for each response. Fixing `df` removes only the
degree-of-freedom rows from the point table. The scale is the
Student-t scale parameter. The include policy keeps unmeasured
positions and leaves a wholly unmeasured unit at the prior.

### [Fit Tweedie responses with estimated or fixed power](@id fit-tweedie-variational)

In `amounts`, each response measures a nonnegative quantity. The
Tweedie model includes an exact mass at zero and a continuous
distribution for positive values. Both fits use a log link and a
separate dispersion for each response. With `tweedie()`, each response
also has its own estimated variance power. Use `tweedie(p = 1.55)`
to fix that power for all responses.

```r
formula <- responses(r1, r2, r3, r4, r5, r6, r7) ~
  1 + latent(1 | unit, d = 2, unique = FALSE)
control <- gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
policy <- miss_control(response = "include")
va_tweedie <- gllvmTMB(formula, data = amounts, unit = "unit",
                       family = tweedie(), control = control, missing = policy)
va_fixed <- gllvmTMB(formula, data = amounts, unit = "unit",
                     family = tweedie(p = 1.55), control = control, missing = policy)
estimated <- summary(va_tweedie)$estimates
fixed <- summary(va_fixed)$estimates
dispersion <- exp(estimated$estimate[estimated$parameter == "log_phi_tweedie"])
fixed_dispersion <- exp(fixed$estimate[fixed$parameter == "log_phi_tweedie"])
posterior <- getLV(va_tweedie, se = TRUE)
```

```julia
formula = :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false))
policy = miss_control(response = "include")
va_tweedie = gllvm(formula, amounts; unit = :unit, family = tweedie(),
                    integration = :va, missing = policy)
va_fixed = gllvm(formula, amounts; unit = :unit, family = tweedie(p = 1.55),
                  integration = :va, missing = policy)
estimated = summary(va_tweedie; format = :table).estimates
fixed = summary(va_fixed; format = :table).estimates
dispersion = exp.(estimated.estimate[estimated.parameter .== "log_phi_tweedie"])
fixed_dispersion = exp.(fixed.estimate[fixed.parameter .== "log_phi_tweedie"])
posterior = getLV(va_tweedie; se = true)
```

Use the same measured values in a long R table. The two long
fits use the same family settings as the wide fits.

```r
response_cols <- paste0("r", 1:7)
amounts_long <- reshape(
  amounts, varying = response_cols, idvar = "unit", timevar = "response",
  times = response_cols, v.names = "value", direction = "long"
)
amounts_long$response <- factor(amounts_long$response, levels = response_cols)
formula_long <- value ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE)
va_tweedie_long <- gllvmTMB(
  formula_long, data = amounts_long, response = "response", unit = "unit",
  family = tweedie(), control = control, missing = policy
)
va_fixed_long <- gllvmTMB(
  formula_long, data = amounts_long, response = "response", unit = "unit",
  family = tweedie(p = 1.55), control = control, missing = policy
)
posterior_long <- getLV(va_tweedie_long, se = TRUE)
```

In Julia, reshape your long table `amounts_long` by
unit and response, then use the wide formula defined above. Keep
an explicit missing value for unmeasured cells.

```julia
units = sort(unique(amounts_long.unit))
response_cols = (:r1, :r2, :r3, :r4, :r5, :r6, :r7)
cell_keys = zip(amounts_long.unit, Symbol.(amounts_long.response))
cell_values = Dict(zip(cell_keys, amounts_long.value))
@assert length(cell_values) == length(amounts_long.value) ==
        length(units) * length(response_cols)
amounts_from_long = (;
    unit = units,
    (name => [cell_values[(id, name)] for id in units] for name in response_cols)...,
)
va_tweedie_long = gllvm(formula, amounts_from_long; unit = :unit, family = tweedie(),
                        integration = :va, missing = policy)
va_fixed_long = gllvm(formula, amounts_from_long; unit = :unit, family = tweedie(p = 1.55),
                      integration = :va, missing = policy)
posterior_long = getLV(va_tweedie_long; se = true)
```

The point table stores log dispersion. Its estimated
`logit_p_tweedie` rows use R's bounded power coordinate. For a recorded
coordinate `a`, the natural power is `lo + (hi - lo) * (1 + a / sqrt(1 + a^2)) / 2`,
where `lo = 1 + 1/(1 + exp(12))` and `hi = 1 + 1/(1 + exp(-12))`.
The fixed-power table keeps the dispersion rows and omits the power
rows. The include policy retains unmeasured cells and leaves a wholly
unmeasured unit at its prior. The Julia candidate rejects trial
parameters that make the current normalizing-series window too short.

### [Fit NB1 counts with separate variational dispersions](@id fit-nb1-variational)

In `counts`, each response contains nonnegative integers, including
measured zeros. Use `nbinom1()` for a log mean and a variance of
`μ * (1 + φ)`. This variational fit estimates one dispersion `φ`
per response. Its point summary stores the dispersion on the log
scale.

```r
formula <- responses(r1, r2, r3, r4, r5, r6, r7) ~
  1 + latent(1 | unit, d = 2, unique = FALSE)
control <- gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
policy <- miss_control(response = "include")
va_nb1 <- gllvmTMB(formula, data = counts, unit = "unit",
                   family = nbinom1(), control = control, missing = policy)
estimates <- summary(va_nb1)$estimates
dispersion <- exp(estimates$estimate[estimates$parameter == "log_phi_nbinom1"])
posterior <- getLV(va_nb1, se = TRUE)
```

```julia
formula = :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false))
policy = miss_control(response = "include")
va_nb1 = gllvm(formula, counts; unit = :unit, family = nbinom1(),
                 integration = :va, missing = policy)
estimates = summary(va_nb1; format = :table).estimates
dispersion = exp.(estimates.estimate[estimates.parameter .== "log_phi_nbinom1"])
posterior = getLV(va_nb1; se = true)
```

In long R data, keep one count per unit and response. Keep zero
counts as measured values.

```r
response_cols <- paste0("r", 1:7)
counts_long <- reshape(
  counts, varying = response_cols, idvar = "unit", timevar = "response",
  times = response_cols, v.names = "value", direction = "long"
)
counts_long$response <- factor(counts_long$response, levels = response_cols)
va_nb1_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE),
  data = counts_long, response = "response", unit = "unit", family = nbinom1(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
posterior_long <- getLV(va_nb1_long, se = TRUE)
ordination_long <- extract_ordination(va_nb1_long)
estimates_long <- summary(va_nb1_long)$estimates
dispersion_long <- exp(estimates_long$estimate[estimates_long$parameter == "log_phi_nbinom1"])
```

For long input in Julia, reshape `counts_long` by unit and response
and use the same wide formula. Keep missing cells explicit.

```julia
units = sort(unique(counts_long.unit))
response_cols = (:r1, :r2, :r3, :r4, :r5, :r6, :r7)
cell_keys = zip(counts_long.unit, Symbol.(counts_long.response))
cell_values = Dict(zip(cell_keys, counts_long.value))
@assert length(cell_values) == length(counts_long.value) ==
        length(units) * length(response_cols)
counts_from_long = (;
    unit = units,
    (name => [cell_values[(id, name)] for id in units] for name in response_cols)...,
)
va_nb1_long = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    counts_from_long; unit = :unit, family = nbinom1(), integration = :va,
    missing = miss_control(response = "include"),
)
posterior_long = getLV(va_nb1_long; se = true)
ordination_long = extract_ordination(va_nb1_long)
estimates_long = summary(va_nb1_long; format = :table).estimates
dispersion_long = exp.(estimates_long.estimate[estimates_long.parameter .== "log_phi_nbinom1"])
```

The dispersion multiplies the conditional mean in the extra-Poisson
variance. The include policy retains missing positions and leaves a
wholly unmeasured unit at the prior. Use the variational objective
from the fit summary and `getLV` for the conditional latent scores.

### [Fit Delta responses with a shared variational predictor](@id fit-delta-variational)

Both `lognormal_amounts` and `gamma_amounts` have one row per unit
and seven response columns. A measured zero is an absence. The fit
uses the same linear predictor for the occurrence logit and the
positive part. For Delta Lognormal it is the mean of log amounts.
For Delta Gamma it is the log of the positive mean. The wide
variational fit uses the standard logit and log links.

```r
formula <- responses(r1, r2, r3, r4, r5, r6, r7) ~
  1 + latent(1 | unit, d = 2, unique = FALSE)
control <- gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
policy <- miss_control(response = "include")
va_lognormal <- gllvmTMB(formula, data = lognormal_amounts, unit = "unit",
                         family = delta_lognormal(), control = control, missing = policy)
va_gamma <- gllvmTMB(formula, data = gamma_amounts, unit = "unit",
                     family = delta_gamma(), control = control, missing = policy)
lognormal_estimates <- summary(va_lognormal)$estimates
gamma_estimates <- summary(va_gamma)$estimates
log_sd <- exp(lognormal_estimates$estimate[lognormal_estimates$parameter == "log_sigma_lognormal_delta"])
gamma_shape <- exp(-2 * gamma_estimates$estimate[gamma_estimates$parameter == "log_phi_gamma_delta"])
lognormal_scores <- getLV(va_lognormal, se = TRUE)
gamma_scores <- getLV(va_gamma, se = TRUE)
```

```julia
formula = :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false))
policy = miss_control(response = "include")
va_lognormal = gllvm(formula, lognormal_amounts; unit = :unit, family = delta_lognormal(),
                      integration = :va, missing = policy)
va_gamma = gllvm(formula, gamma_amounts; unit = :unit, family = delta_gamma(),
                  integration = :va, missing = policy)
lognormal_estimates = summary(va_lognormal; format = :table).estimates
gamma_estimates = summary(va_gamma; format = :table).estimates
log_sd = exp.(lognormal_estimates.estimate[lognormal_estimates.parameter .== "log_sigma_lognormal_delta"])
gamma_shape = exp.(-2 .* gamma_estimates.estimate[gamma_estimates.parameter .== "log_phi_gamma_delta"])
lognormal_scores = getLV(va_lognormal; se = true)
gamma_scores = getLV(va_gamma; se = true)
```

The same R model can use long input for each family. Keep
measured absences as zero and unmeasured cells as missing.

```r
response_cols <- paste0("r", 1:7)
to_long <- function(wide) {
  long <- reshape(
    wide, varying = response_cols, idvar = "unit", timevar = "response",
    times = response_cols, v.names = "value", direction = "long"
  )
  long$response <- factor(long$response, levels = response_cols)
  long
}
formula_long <- value ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE)
va_lognormal_long <- gllvmTMB(
  formula_long, data = to_long(lognormal_amounts), response = "response", unit = "unit",
  family = delta_lognormal(), control = control, missing = policy
)
va_gamma_long <- gllvmTMB(
  formula_long, data = to_long(gamma_amounts), response = "response", unit = "unit",
  family = delta_gamma(), control = control, missing = policy
)
```

If your Julia inputs are `lognormal_long` and `gamma_long`, reshape
each table by unit and response before fitting.

```julia
response_cols = (:r1, :r2, :r3, :r4, :r5, :r6, :r7)
function to_wide(long)
    units = sort(unique(long.unit))
    cell_keys = zip(long.unit, Symbol.(long.response))
    cell_values = Dict(zip(cell_keys, long.value))
    @assert length(cell_values) == length(long.value) == length(units) * length(response_cols)
    return (; unit = units,
            (name => [cell_values[(id, name)] for id in units] for name in response_cols)...)
end
va_lognormal_long = gllvm(formula, to_wide(lognormal_long); unit = :unit,
                          family = delta_lognormal(), integration = :va, missing = policy)
va_gamma_long = gllvm(formula, to_wide(gamma_long); unit = :unit,
                      family = delta_gamma(), integration = :va, missing = policy)
```

`log_sd` is the standard deviation of log positive amounts.
The Gamma table stores `log(φ)` and its shape is `1 / φ²`.
Both scale parameters are fitted per response. The include policy
retains unmeasured cells and keeps a wholly unmeasured unit at the
latent prior. The native matrix likelihood entry points retain
their existing predictor and dispersion defaults.

### [Fit ordinal probit responses with a variational objective](@id fit-ordinal-probit-variational)

Use integer category codes starting at one in `ratings`. The seven
responses can have different numbers of categories. The first
cutpoint is zero in each response. A response with two categories
has only that fixed cutpoint. Use the include policy to keep the
original positions of missing ratings.

```r
formula <- responses(r1, r2, r3, r4, r5, r6, r7) ~
  1 + latent(1 | unit, d = 2, unique = FALSE)
control <- gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
policy <- miss_control(response = "include")
va_ratings <- gllvmTMB(formula, data = ratings, unit = "unit",
                       family = ordinal_probit(), control = control, missing = policy)
estimates <- summary(va_ratings)$estimates
log_spacings <- estimates$estimate[estimates$parameter == "ordinal_log_increments"]
posterior <- getLV(va_ratings, se = TRUE)
```

```julia
formula = :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false))
policy = miss_control(response = "include")
va_ratings = gllvm(formula, ratings; unit = :unit, family = ordinal_probit(),
                    integration = :va, missing = policy)
estimates = summary(va_ratings; format = :table).estimates
log_spacings = estimates.estimate[estimates.parameter .== "ordinal_log_increments"]
posterior = getLV(va_ratings; se = true)
```

For long R data, keep the original integer code in `value` and the
response identity in `response`. Each response keeps its own categories.

```r
response_cols <- paste0("r", 1:7)
ratings_long <- reshape(
  ratings, varying = response_cols, idvar = "unit", timevar = "response",
  times = response_cols, v.names = "value", direction = "long"
)
ratings_long$response <- factor(ratings_long$response, levels = response_cols)
va_ratings_long <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE),
  data = ratings_long, response = "response", unit = "unit", family = ordinal_probit(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE),
  missing = miss_control(response = "include")
)
posterior_long <- getLV(va_ratings_long, se = TRUE)
ordination_long <- extract_ordination(va_ratings_long)
estimates_long <- summary(va_ratings_long)$estimates
log_spacings_long <- estimates_long$estimate[estimates_long$parameter == "ordinal_log_increments"]
```

For Julia, reshape `ratings_long` to the wide input used by the
variational formula. Preserve the original codes and missing ratings.

```julia
units = sort(unique(ratings_long.unit))
response_cols = (:r1, :r2, :r3, :r4, :r5, :r6, :r7)
cell_keys = zip(ratings_long.unit, Symbol.(ratings_long.response))
cell_values = Dict(zip(cell_keys, ratings_long.value))
@assert length(cell_values) == length(ratings_long.value) ==
        length(units) * length(response_cols)
ratings_from_long = (;
    unit = units,
    (name => [cell_values[(id, name)] for id in units] for name in response_cols)...,
)
va_ratings_long = gllvm(
    :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false)),
    ratings_from_long; unit = :unit, family = ordinal_probit(), integration = :va,
    missing = miss_control(response = "include"),
)
posterior_long = getLV(va_ratings_long; se = true)
ordination_long = extract_ordination(va_ratings_long)
estimates_long = summary(va_ratings_long; format = :table).estimates
log_spacings_long = estimates_long.estimate[estimates_long.parameter .== "ordinal_log_increments"]
```

Each response contributes `K - 2` log spacings to the point table,
where `K` is its largest observed code. To read the thresholds on
their original scale, exponentiate the spacings, cumulatively sum
within each response, and prepend the fixed zero for that response.
The score SDs are conditional on the fitted model.

### [Choose a link for grouped binomial variational fits](@id fit-binomial-links-variational)

The columns `s1` through `s5` in `counts` contain successes,
and `f1` through `f5` contain failures. Use an explicit probit
or complementary log-log link with the Gauss–Hermite objective.
The default binomial link is logit. Select the Jaakkola–Jordan
bound explicitly for the logit model.

```r
formula <- responses(r1 = cbind(s1, f1), r2 = cbind(s2, f2), r3 = cbind(s3, f3),
                     r4 = cbind(s4, f4), r5 = cbind(s5, f5)) ~
  1 + latent(1 | unit, d = 1, unique = FALSE)
gh <- gllvmTMBcontrol(integration = "va", se = FALSE, va_eval_method = "gh", warn_runaway = FALSE)
jj <- gllvmTMBcontrol(integration = "va", se = FALSE, va_eval_method = "jj", warn_runaway = FALSE)
policy <- miss_control(response = "include")
va_probit <- gllvmTMB(formula, counts, unit = "unit", family = binomial(link = "probit"),
                     control = gh, missing = policy)
va_cloglog <- gllvmTMB(formula, counts, unit = "unit", family = binomial(link = "cloglog"),
                      control = gh, missing = policy)
va_jj <- gllvmTMB(formula, counts, unit = "unit", family = binomial(),
                 control = jj, missing = policy)
probit_scores <- getLV(va_probit, se = TRUE)
cloglog_scores <- getLV(va_cloglog, se = TRUE)
jj_scores <- getLV(va_jj)
```

```julia
formula = :(responses(r1 = cbind(s1, f1), r2 = cbind(s2, f2), r3 = cbind(s3, f3),
                     r4 = cbind(s4, f4), r5 = cbind(s5, f5)) ~
            1 + latent(1 | unit, d = 1, unique = false))
policy = miss_control(response = "include")
va_probit = gllvm(formula, counts; unit = :unit, family = GLLVModels.Binomial(),
                  link = ProbitLink(), integration = :va, missing = policy)
va_cloglog = gllvm(formula, counts; unit = :unit, family = GLLVModels.Binomial(),
                   link = CLogLogLink(), integration = :va, missing = policy)
va_jj = gllvm(formula, counts; unit = :unit, family = GLLVModels.Binomial(),
              integration = :va, va_eval_method = :jj, missing = policy)
probit_scores = getLV(va_probit; se = true)
cloglog_scores = getLV(va_cloglog; se = true)
jj_scores = getLV(va_jj)
```

The same link and bound choices apply to the R long formula.
Keep both count components on each row, and mark both missing
for a zero-trial cell under the include policy.

```r
counts_long <- do.call(rbind, lapply(seq_len(5L), function(j) {
  successes <- counts[[paste0("s", j)]]
  failures <- counts[[paste0("f", j)]]
  data.frame(unit = counts$unit, response = paste0("r", j), successes, failures)
}))
zero_trials <- which(counts_long$successes + counts_long$failures == 0L)
counts_long[zero_trials, c("successes", "failures")] <- NA_integer_
counts_long$response <- factor(counts_long$response, levels = paste0("r", 1:5))
formula_long <- cbind(successes, failures) ~
  0 + response + latent(0 + response | unit, d = 1, unique = FALSE)
va_probit_long <- gllvmTMB(formula_long, counts_long, response = "response", unit = "unit",
                          family = binomial(link = "probit"), control = gh, missing = policy)
va_cloglog_long <- gllvmTMB(formula_long, counts_long, response = "response", unit = "unit",
                           family = binomial(link = "cloglog"), control = gh, missing = policy)
va_jj_long <- gllvmTMB(formula_long, counts_long, response = "response", unit = "unit",
                      family = binomial(), control = jj, missing = policy)
```

For Julia, reshape the two measured count components together
from `counts_long`. This keeps the original trial total for each
unit and response.

```julia
units = sort(unique(counts_long.unit))
response_cols = ("r1", "r2", "r3", "r4", "r5")
cell_keys = zip(counts_long.unit, String.(counts_long.response))
pairs_by_cell = Dict(zip(cell_keys, zip(counts_long.successes, counts_long.failures)))
@assert length(pairs_by_cell) == length(counts_long.unit) ==
        length(units) * length(response_cols)
pairs = [pairs_by_cell[(id, response)] for id in units, response in response_cols]
counts_from_long = (;
    unit = units,
    (Symbol("s", j) => first.(pairs[:, j]) for j in eachindex(response_cols))...,
    (Symbol("f", j) => last.(pairs[:, j]) for j in eachindex(response_cols))...,
)
va_probit_long = gllvm(formula, counts_from_long; unit = :unit, family = GLLVModels.Binomial(),
                  link = ProbitLink(), integration = :va, missing = policy)
va_cloglog_long = gllvm(formula, counts_from_long; unit = :unit, family = GLLVModels.Binomial(),
                   link = CLogLogLink(), integration = :va, missing = policy)
va_jj_long = gllvm(formula, counts_from_long; unit = :unit, family = GLLVModels.Binomial(),
              integration = :va, va_eval_method = :jj, missing = policy)
```

A cell with zero trials stays in the fitted grid under the
include policy and contributes no likelihood. The Gauss–Hermite
fits report `ELBO_GH` and can return conditional score SDs.
The JJ fit reports `ELBO_JJ` and exposes point scores.

### [Fit responses with column metadata](@id fit-wide-response-metadata)

Use one row per unit in `wide` and one row per response in the
metadata table. The `pathway` column below assigns each response to a
group. The fixed intercept and `x` slope vary by pathway. The random
intercept and slope vary by response, with covariance tied through
`K`. Set `rho = 0.58` to fix the strength of that response kernel.

```r
library(gllvmTMB)
fit <- gllvmTMB(
  responses(r01, r02, r03, r10, r11, r12) ~ 0 + pathway + x:pathway +
    kernel_coef(1 + x | trait, K = K, rho = 0.58),
  data = wide, unit = "unit", column_data = metadata
)
covariance <- extract_Sigma(fit, level = "column_coef")
```

```julia
using GLLVModels
fit = gllvm(
    :(responses(r01, r02, r03, r10, r11, r12) ~ 0 + pathway + pathway & x +
      kernel_coef(1 + x | response, K = K, rho = 0.58)),
    wide; unit = :unit, column_data = metadata, kernel_env = (; K), kernel_labels,
)
covariance = extract_Sigma(fit; level = :column_coef)
```

Use `response` as the metadata key in Julia. R currently uses the
synthetic key `trait` when it expands `responses(...)`. The key values
are the measurement column names in `wide`. The metadata may be
in any order. The `kernel_labels` vector describes the order of the
rows and columns of `K`.

Julia's `pathway & x` and R's `x:pathway` both fit one slope per
pathway. A bare wide `x` instead fits one slope per response. Use
`shared(x)` for a common slope. Fit `kernel_slope` on a long
table, or use the no-intercept coefficient term
`kernel_coef(0 + x | response, K = K, rho = 1)` on a Julia wide table.

Use the long layout when the measurements already have one row per
unit and response. The separate metadata table uses `response` as its
key in both languages for this long call.

```r
metadata_long <- metadata
names(metadata_long)[names(metadata_long) == "trait"] <- "response"
fit_long <- gllvmTMB(
  value ~ 0 + pathway + x:pathway +
    kernel_coef(1 + x | response, K = K, rho = 0.58),
  data = long, unit = "unit", response = "response", column_data = metadata_long
)
covariance_long <- extract_Sigma(fit_long, level = "column_coef")
```

```julia
fit_long = gllvm(
    :(value ~ 0 + pathway + pathway & x +
      kernel_coef(1 + x | response, K = K, rho = 0.58)),
    long; unit = :unit, response = :response, column_data = metadata,
    kernel_env = (; K), kernel_labels,
)
covariance_long = extract_Sigma(fit_long; level = :column_coef)
```

Both formulas use the same pathway intercepts and slopes. Keep the
same unit values, response labels and kernel entries when reshaping
the measurements.

### [Fit independent response coefficients](@id fit-iid-response-coefficients)

Use `column_coef` when each response has its own random coefficients
and the response columns are independent. This long Gaussian
example fits a common intercept and slope alongside the random
intercept and slope for each response.

```r
library(gllvmTMB)
fit <- gllvmTMB(
  value ~ 1 + x + column_coef(1 + x | response),
  data = long, unit = "unit", response = "response"
)
covariance <- extract_Sigma(fit, level = "column_coef")
```

```julia
using GLLVModels
fit = gllvm(
    :(value ~ 1 + x + column_coef(1 + x | response)),
    long; unit = :unit, response = :response,
)
covariance = extract_Sigma(fit; level = :column_coef)
```

Use `|` for a full intercept–slope covariance or `||` for
separate variances. The extractor returns the covariance of the
coefficient basis. No kernel strength is estimated. The Julia
route also accepts wide `responses(...)` formulas with keyed
`column_data`, as in the [wide metadata example](#fit-wide-response-metadata).
Use a Gaussian table with numeric random predictors.

### [Fit response coefficients with missing measurements](@id fit-response-coefficients-with-missing)

Here `x_var` can differ between responses measured in the same
unit. Some measurements in the long table are missing. Retain
their positions to obtain conditional fitted values at those
positions.

```r
library(gllvmTMB)
fit <- gllvmTMB(
  value ~ 1 + x_var + kernel_coef(1 + x_var | response, K = K, rho = 0.58),
  data = long, response = "response", unit = "unit",
  missing = miss_control(response = "include")
)
fitted_values <- fitted(fit)
observed <- nobs(fit)
```

```julia
using GLLVModels
fit = gllvm(
    :(value ~ 1 + x_var + kernel_coef(1 + x_var | response, K = K, rho = 0.58)),
    long; response = :response, unit = :unit, kernel_env = (; K), kernel_labels,
    missing = miss_control(response = "include"),
)
fitted_values = fitted(fit)
observed = nobs(fit)
```

With the default `miss_control(response = "drop")`, fitted values
follow the observed input rows. With `"include"`, they follow
all input rows. Both options fit the same observed measurements.
The model frame and the fixed-effect model matrix contain only
the observed rows. The same missing-measurement options work for
wide Gaussian coefficient formulas and for `column_coef`.
Supply the predictor values used on each retained row.

### [Predict Gaussian response coefficients](@id predict-response-coefficients)

Use the fit from the [missing measurements example](#fit-response-coefficients-with-missing).
Training predictions include the fitted response-column effects.
The fresh table `new` is long, with the predictor `x_var` and the
unit and response labels. Supply any response metadata used by
the fixed model, such as `pathway`.

```r
training <- predict(fit)
fixed_training <- predict(fit, re_form = ~0)
fresh <- predict(fit, newdata = new, re_form = ~0)
```

```julia
training = predict(fit)
fixed_training = predict(fit; re_form = :zero)
fresh = predict(fit, new; re_form = :zero)
```

Both engines return an `est` column. The fresh table keeps its
input columns and row order. Predictors with missing values give
missing estimates in place. Use the response labels and factor
levels from the fit.

On fresh data, the default call warns that response-column
effects are omitted and returns fixed-effect predictions. Use
`re_form = :zero` in Julia or `re_form = ~0` in R to request those
predictions directly. Use `fitted(fit)` in Julia for a vector of
conditional training means.

To report training standard errors, fit with uncertainty enabled.

```r
fit_se <- gllvmTMB(
  value ~ 1 + x_var + kernel_coef(1 + x_var | response, K = K, rho = 0.58),
  data = long, unit = "unit", response = "response",
  missing = miss_control(response = "include"),
  control = gllvmTMBcontrol(se = TRUE)
)
training_se <- predict(fit_se, se.fit = TRUE)
```

```julia
fit_se = gllvm(
    :(value ~ 1 + x_var + kernel_coef(1 + x_var | response, K = K, rho = 0.58)),
    long; unit = :unit, response = :response, kernel_env = (; K), kernel_labels,
    missing = miss_control(response = "include"), se = true,
)
training_se = predict(fit_se; se_fit = true)
```

These errors propagate fixed-effect uncertainty while holding the fitted
response-column effects fixed. The standard errors are identical for
conditional and fixed-only training predictions. Fresh predictions are
point estimates.

### [Report Wald intervals for fixed coefficients](@id wald-response-coefficients)

Use the Gaussian response-coefficient fit with standard errors enabled
above. The two fitted coefficients are the common intercept and the
fixed slope on `x_var`.

```r
confint(fit_se, parm = "(Intercept)", method = "wald", level = 0.90)
confint(fit_se, parm = "b_fix[2]", method = "wald", level = 0.90)
```

```julia
confint(fit_se, "(Intercept)"; method = :wald, level = 0.90)
confint(fit_se, "b_fix[2]"; method = :wald, level = 0.90)
```

The bounds use the fixed-effect block of the joint covariance.
Julia defaults to Wald for this fitted class. Fit with `se = true`
to retain that covariance. These intervals describe fixed coefficients.

### [Read model criteria and residual degrees of freedom](@id model-criteria-response-coefficients)

The fitted likelihood uses the same observed cells whether missing
outcomes are dropped or their positions are kept for prediction.
Use the fit from the [missing measurements example](#fit-response-coefficients-with-missing).

```r
c(nobs = nobs(fit), residual_df = df.residual(fit), AIC = AIC(fit), BIC = BIC(fit))
```

```julia
(; nobs = nobs(fit), residual_df = dof_residual(fit), AIC = aic(fit), BIC = bic(fit))
```

The residual degrees of freedom subtract the estimated parameter
count from the observed-cell count. BIC uses the same observed-cell
count. `aic(fit; k = 3.5)` corresponds to R's `AIC(fit, k = 3.5)`.

### [Check Gaussian response-coefficient residuals](@id check-response-coefficient-residuals)

Use the fitted model from the [missing measurements example](#fit-response-coefficients-with-missing).
The residual report uses conditional fitted means and the fitted
Gaussian residual standard deviation. Select two responses to
inspect their normal Q–Q plots.

```r
rows <- residuals(fit, trait = c("r01", "r02"), seed = 59)
check <- predictive_check(fit, type = "rq_qq", trait = c("r01", "r02"), seed = 59)
check
```

```julia
report = residuals(fit; response = ["r01", "r02"], seed = 59)
rows = diagnostic_table(report)
check = predictive_check(fit; type = :rq_qq, response = ["r01", "r02"], seed = 59)
check
```

The table retains the fitted row positions. With
`miss_control(response = "include")`, a missing measurement has
status `missing_response` and a missing residual. The plot uses
only the measured rows. For CDF-scale residuals, use
`scale = "uniform"` in R or `scale = :uniform` in Julia.

### [Simulate responses and check their ranks](@id simulate-response-coefficients)

Use the fit from the [missing measurements example](#fit-response-coefficients-with-missing).
Conditional simulation draws Gaussian observations around the
fitted means. Each column is a replicate, and each row
corresponds to a retained training row. Missing measurements
stay missing in every replicate.

```r
draws <- simulate(fit, nsim = 3, seed = 914, condition_on_RE = TRUE)
rows <- residuals(fit, type = "simulation_rank", nsim = 50, seed = 914)
```

```julia
draws = simulate(fit; nsim = 3, seed = 914, condition_on_RE = true)
report = residuals(fit; type = :simulation_rank, nsim = 50, seed = 914)
rows = diagnostic_table(report)
```

With the default simulation setting, both packages warn that
they are reusing the fitted response-column effects. Set
`condition_on_RE = true` in Julia or `TRUE` in R to request
those draws explicitly. For fresh-data simulation, both use
the fixed-effect predictions and keep missing predictor
positions. An explicit Julia `seed` selects the compatible
R normal stream for these fits. Supply a Julia `rng` to use
that generator.

### Compare fixed kernels before fitting

`diagnose_kernel_separability` compares the off-diagonal entries of
kernels on the same units. The matrices may list those units in different
orders. Supply names on both axes in R or pass the fitted order of each
matrix with `levels` in Julia. Each pair reports the similarity and its
classification under the selected thresholds.

```r
library(gllvmTMB)

labels <- c("u3", "u1", "u2")
phy <- matrix(c(1, .3, 0, .3, 1, 0, 0, 0, 1), 3,
              dimnames = list(labels, labels))
network <- matrix(c(1, .24, .18, .24, 1, 0, .18, 0, 1), 3,
                  dimnames = list(labels, labels))
order <- c(2, 3, 1)
report <- diagnose_kernel_separability(phy = phy, network = network[order, order])
report$pairs
```

```julia
using GLLVModels

labels = ["u3", "u1", "u2"]
phy = [1 .3 0; .3 1 0; 0 0 1]
network = [1 .24 .18; .24 1 0; .18 0 1]
order = [2, 3, 1]
report = diagnose_kernel_separability(
    (; phy, network = network[order, order]); levels = [labels, labels[order]],
)
report.pairs
```

For these kernels the similarity is 0.8 and the pair has high overlap.

### [Predict covariance from a fitted cross-lineage kernel](@id fitted-cross-covariance)

Use a complete Gaussian response table with one measured value per response
and unit. Here `unit_group` links each unit to a kernel row. In Julia, `Y`
is the response-by-unit matrix, `groups` gives kernel positions for its
columns, and `kernel_labels` names the kernel rows in order. The two fits
use the same kernel `K`, built with a fixed bridge strength of 0.6.

```r
library(gllvmTMB)
fit <- gllvmTMB(
  value ~ 0 + response + kernel_latent(unit_group, K = K, d = 3,
                                      name = "cross", unique = FALSE),
  data = long, unit = "unit", response = "response"
)
pairs <- predict_cross_covariance(
  fit, level = "cross", row_levels = c("H3", "H1"), col_levels = c("P2", "P1"),
  row_traits = c("h_defence", "h_size"), col_traits = c("p_attack", "p_size")
)
```

```julia
using GLLVModels
source = SourceCovariance(K; groups, name = :cross, mode = :latent, rank = 3)
fit = gllvm(@formula(value ~ 1), Y, NamedTuple(); sources = [source])
pairs = predict_cross_covariance(
    fit; level = :cross, level_names = kernel_labels, trait_names = response_labels,
    row_levels = ["H3", "H1"], col_levels = ["P2", "P1"],
    row_traits = ["h_defence", "h_size"], col_traits = ["p_attack", "p_size"], rho = 0.6,
)
```

Both tables put the first row selector in the fastest-varying position
and report `kernel_value * gamma_shape` as `covariance`. The fixed
`rho` is already in the kernel. In Julia, pass it to record that value
in the table. Supply `host_levels` and `partner_levels` in Julia to use
those sets when `row_levels` or `col_levels` are omitted.

### [Read the scores that generated simulated data](@id read-simulated-scores)

Give the simulator a loading matrix for each desired tier. Here the
unit tier shares a score across all observations at a site. The
`unit_obs` tier has a separate score for each site-by-species observation.

```r
library(gllvmTMB)
B <- matrix(c(0.8, -0.3, 0.4), ncol = 1)
W <- matrix(c(0.7, 0.1, 0.4, -0.5, 0.2, 0.5), ncol = 2)
sim <- simulate_site_trait(n_sites = 12, n_species = 2, n_traits = 3,
                           mean_species_per_site = 1000, n_predictors = 0,
                           Lambda_B = B, Lambda_W = W, seed = 91)
unit_scores <- extract_latent_scores(sim, level = "unit")
obs_scores <- extract_latent_scores(sim, level = "unit_obs")
```

```julia
using GLLVModels
B = reshape([0.8, -0.3, 0.4], :, 1)
W = [0.7 -0.5; 0.1 0.2; 0.4 0.5]
sim = simulate_site_trait(; n_sites = 12, n_species = 2, n_traits = 3,
                           mean_species_per_site = 1000, n_predictors = 0,
                           Lambda_B = B, Lambda_W = W, seed = 91)
unit_scores = extract_latent_scores(sim; level = :unit, format = :matrix)
obs_scores = extract_latent_scores(sim; level = :unit_obs, format = :matrix)
```

Use Julia's `format = :matrix` to get the row order and labels shown in
the R example. Julia sorts the two components of each observation key
as text. R uses the session's factor collation. The default
Julia matrix follows the stored simulator order. A tier without loadings
returns `nothing` in Julia and `NULL` in R. Compare row keys, dimensions
and the reconstruction from each engine's scores. A repeated seed gives
repeatable values within each engine.

### [Inspect the Gaussian fitted design](@id inspect-the-wide-gaussian-fitted-design)

Reuse the fits from the [wide Gaussian example](@ref "Fit the same wide Gaussian model in R and Julia")
and its [long companion](@ref "Fit the same model from long data").
The fixed-effect design has one row per measured cell. Both wide
fits vary responses within the supplied unit order. R retains the
fitted row order for long input. Julia sorts the fitted units and
response labels. Match rows by unit and response when comparing
the two layouts.

```r
wide_design <- model.matrix(fit)
long_design <- model.matrix(fit_long)
wide_df <- df.residual(fit)
long_df <- df.residual(fit_long)
```

```julia
wide_design = modelmatrix(fit)
long_design = modelmatrix(fit_long)
wide_df = dof_residual(fit)
long_df = dof_residual(fit_long)
```

For example, use `contrasts = Dict(:treatment => EffectsCoding(base = "urban"))`
when fitting a treatment factor whose R reference uses sum contrasts
with urban as the final level. Use `modelmatrix(fit)` to retrieve that
design after fitting.

R's `df.residual(fit)` and Julia's `dof_residual(fit)` both subtract
the number of freely estimated parameters from the measured-cell count.
For native Julia fits that require the data to count observations,
pass the fitted response matrix and any observation mask as
`dof_residual(fit, Y; mask)`. A weighted Poisson objective that refuses
ordinary log likelihood also refuses this residual count. The native
Poisson and binomial methods require a retained likelihood-fitting
record. R variational fits refuse the residual count, and Julia
variational fits have no likelihood-fitting record.

### Recover the fitted training frame and terms

See the [Julia-engine example](#bridge-training-design) for the pinned
bridge's training-data availability.

R's `model.frame(fit)` and Julia's `modelframe(fit)` return the measured
training rows. R orders the frame by its fitted data. Julia's wide
Gaussian frame uses input unit order, with responses varying within
unit. Julia returns a named tuple of columns. `terms(fit)` gives the
fixed-effect formula, including the response indicators for separate
intercepts.

Use both fits from the Gaussian example. The Julia long call uses
`keep_data = true` to retain its formula and frame. The frames hold
the outcome and response fields for this example. Use the fitted
row order to associate those fields with units.

```r
wide_frame <- model.frame(fit)
long_frame <- model.frame(fit_long)
wide_terms <- terms(fit)
long_terms <- terms(fit_long)
```

```julia
wide_frame = modelframe(fit)
long_frame = modelframe(fit_long)
wide_terms = terms(fit)
long_terms = terms(fit_long)
```

The long Gaussian frame follows sorted units and responses. Rows whose
responses were left out of the fit are omitted. The retained design
contains the factor contrasts used at fitting.

#### Poisson fits with one intercept per response

Use the same count data as either a wide table `counts_wide` with columns
`unit`, `a`, `b`, and `c`, or a long table `counts_long` with `unit`,
`response`, and `count`. These formulas fit one latent axis and a
separate intercept for each response.

```r
policy <- miss_control(response = "include")
wide_fit <- gllvmTMB(
  responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  data = counts_wide, unit = "unit", family = poisson(), missing = policy
)
long_fit <- gllvmTMB(
  count ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
  data = counts_long, response = "response", unit = "unit", family = poisson(), missing = policy
)
model.frame(wide_fit)
model.matrix(long_fit)
terms(long_fit)
```

```julia
policy = miss_control(response = "include")
wide_fit = gllvm(
    :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    counts_wide; unit = :unit, family = Poisson(), keep_data = true, missing = policy,
)
long_fit = gllvm(
    @formula(count ~ 1), counts_long;
    response = :response, unit = :unit, family = Poisson(), K = 1,
    keep_data = true, missing = policy,
)
modelframe(wide_fit)
modelmatrix(long_fit)
terms(long_fit)
```

The frame and matrix have one row per measured count, including zeros.
On these Poisson fits, long frames use input row order. Wide frames use
the table's unit order and the formula's response order within each
unit. Julia's wide frame uses `value` and `response`. Pass
`format = :r_table` to `modelframe` or `terms` for the wide names
`.y_wide_` and `trait` at the R pin. The columns of `modelmatrix(fit)`
follow `coefnames(fit)`.

#### Check retained Poisson predictions

Use the retained fits above. Plot randomized-quantile residuals
with `type = "rq_qq"` in R or `type = :rq_qq` in Julia. Choose
`residual_type = "simulation_rank"` in R or `:simulation_rank` in Julia
for ranks based on fitted-model draws.

```r
grouped <- predictive_check(wide_fit, type = "stat_grouped",
                            stat = "zero_fraction", nsim = 25, seed = 4371)
density <- predictive_check(long_fit, type = "dens_overlay",
                            trait = "b", nsim = 25, seed = 4371)
diagnostic_table(grouped)
```

```julia
grouped = predictive_check(wide_fit; type = :stat_grouped,
                           stat = :zero_fraction, nsim = 25, seed = 4371)
density = predictive_check(long_fit; type = :dens_overlay,
                           response = "b", nsim = 25, seed = 4371)
diagnostic_table(grouped)
```

Set `type = :rootogram` in Julia or `type = "rootogram"` in R to compare
count frequencies. `max_count` sets the threshold of the pooled tail.
Grouped summaries and rootograms use measured counts. A density
table retains the missing positions under `response = "include"`.
A weighted wide Poisson fit takes a weight per unit. Zero-weight
measurements still appear in the diagnostics. The weighted objective
requires a separate inference method, so ordinary likelihood and Wald
reporting continue to refuse nonunit weights.

#### Predict Poisson counts on new rows

Reuse the retained Poisson `wide_fit` and `long_fit` above. Supply one
row per unit and response to either fit. Known units use their fitted
latent scores. The new unit uses the response intercept alone.
`row_key` identifies each prediction and is carried through to the table.

```r
new_unit <- max(counts_wide$unit) + 1L
fresh <- data.frame(
  unit = c(counts_wide$unit[2], new_unit, counts_wide$unit[1]),
  response = c("b", "a", "c"),
  row_key = c("known-b", "new-a", "known-c")
)

# The pinned R wide fit expects the legacy label on stacked newdata.
fresh_wide <- fresh
names(fresh_wide)[names(fresh_wide) == "response"] <- "trait"
wide_response <- predict(wide_fit, newdata = fresh_wide, type = "response")
long_response <- predict(long_fit, newdata = fresh, type = "response")

fixed_rows <- fresh[c("response", "row_key")]
fixed_link <- predict(long_fit, newdata = fixed_rows, type = "link", re_form = ~0)
```

```julia
new_unit = maximum(counts_wide.unit) + 1
fresh = (;
    unit = [counts_wide.unit[2], new_unit, counts_wide.unit[1]],
    response = ["b", "a", "c"],
    row_key = ["known-b", "new-a", "known-c"],
)

wide_response = predict(wide_fit, fresh; type = :response, format = :r_table)
long_response = predict(long_fit, fresh; type = :response, format = :r_table)

fixed_rows = (; fresh.response, fresh.row_key)
fixed_link = predict(long_fit, fixed_rows; type = :link, re_form = :zero, format = :r_table)
```

The response predictions are expected counts. Julia uses this scale by
default. R defaults to log means. The fixed-effects calls return log means
and can omit the
`unit` column. The same fixed-effects request on a grouped binomial fit
returns a point probability on the response scale using the response
label alone, so the prediction table can omit unit labels and trial totals.

#### [Predict Poisson counts at a new exposure](@id predict-poisson-counts-at-a-new-exposure)

Download the [count and exposure table](assets/poisson-retained-exposure.csv).
Both fits use the log of exposure as a known offset with coefficient one.
A larger exposure increases the expected count at the same underlying rate.

```r
library(gllvmTMB)

long <- read.csv("poisson-retained-exposure.csv")
wide <- reshape(long, idvar = "unit", timevar = "response",
                v.names = "value", direction = "wide")
names(wide) <- sub("^value\\.", "", names(wide))
wide_fit <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + offset(log_exposure) +
    latent(1 | unit, d = 1, unique = FALSE),
  wide, unit = "unit", family = poisson()
)
long_fit <- gllvmTMB(
  value ~ 0 + response + offset(log_exposure) +
    latent(0 + response | unit, d = 1, unique = FALSE),
  long, unit = "unit", response = "response", family = poisson()
)
fresh <- data.frame(unit = c(5L, 5L, 104L), response = c("a", "a", "d"),
                    log_exposure = c(0.1, 0.8, 0.3))
wide_fresh <- fresh
names(wide_fresh)[2] <- "trait"
wide_link <- predict(wide_fit, newdata = wide_fresh, type = "link")$est
long_link <- predict(long_fit, newdata = fresh, type = "link")$est
```

```julia
using DelimitedFiles, GLLVModels
using Distributions: Poisson

rows = readdlm("poisson-retained-exposure.csv", ',', Any; skipstart = 1)
long = (; unit = Int.(rows[:, 1]), response = String.(rows[:, 2]),
        value = Int.(rows[:, 3]), log_exposure = Float64.(rows[:, 4]))
labels = ["a", "b", "c", "d"]
a, b, c, d = (long.value[long.response .== label] for label in labels)
wide = (; unit = unique(long.unit), a, b, c, d,
        log_exposure = long.log_exposure[long.response .== "a"])
wide_fit = gllvm(
    :(responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    wide; unit = :unit, family = Poisson(), keep_data = true, offset = :log_exposure,
)
long_fit = gllvm(@formula(value ~ 1), long; unit = :unit, response = :response,
                 family = Poisson(), K = 1, keep_data = true, offset = :log_exposure)
fresh = (; unit = [5, 5, 104], response = ["a", "a", "d"],
         log_exposure = [0.1, 0.8, 0.3])
wide_link = predict(wide_fit, fresh; type = :link, format = :r_vector)
long_link = predict(long_fit, fresh; type = :link, format = :r_vector)
```

Both rows for unit 5 use its original latent mode. Their log means
differ by 0.7, the change in log exposure. Unit 104 uses the response
intercept plus its own log exposure. In Julia,
`re_form = :zero` uses population effects on all rows. Supply a finite
offset for each fresh row, using the fitted column name or Julia's
explicit `offset` keyword.

#### [Fit retained Poisson counts with row weights](@id retained-poisson-row-weights)

Use the same [count and exposure table](assets/poisson-retained-exposure.csv).
Each long row can carry its own likelihood weight. The wide weight
vector has one entry per unit, so use long data when two responses at
one unit have different weights. In the example a zero-weight measured
count stays in the diagnostic report, and a missing outcome stays
visible under `response = "include"` with a missing residual.

```r
data <- read.csv("poisson-retained-exposure.csv")
data$case_weight <- c(0.5, 0.8, 1.2, 1.7)[
  1L + (data$unit + 2L * match(data$response, letters)) %% 4L
]
data$case_weight[data$unit == 17L] <- 0
data$value[17L] <- NA
weighted <- gllvmTMB(
  value ~ 0 + response + offset(log_exposure),
  data = data, unit = "unit", response = "response", family = poisson(),
  weights = case_weight, missing = miss_control(response = "include")
)
weights_rq <- diagnostic_table(residuals(weighted, seed = 173))
nobs(weighted)
head(weights_rq)
```

```julia
using DelimitedFiles, GLLVModels
using Distributions: Poisson
rows = readdlm("poisson-retained-exposure.csv", ',', Any; skipstart = 1)
unit = Int.(rows[:, 1])
response = String.(rows[:, 2])
value = Union{Int,Missing}[Int(x) for x in rows[:, 3]]
case_weight = [(0.5, 0.8, 1.2, 1.7)[1 + (u + 2 * (only(r) - 'a' + 1)) % 4]
               for (u, r) in zip(unit, response)]
case_weight[unit .== 17] .= 0
value[17] = missing
data = (; unit, response, value, case_weight, log_exposure = Float64.(rows[:, 4]))
weighted = gllvm(@formula(value ~ 1), data; K = 0, unit = :unit, response = :response,
    family = Poisson(), keep_data = true, offset = :log_exposure, weights = :case_weight,
    missing = miss_control(response = "include"),
)
weights_rq = diagnostic_table(residuals(weighted; type = :randomized_quantile, seed = 173))
nobs(weighted)
weights_rq
```

Nonunit likelihood weights fit a weighted objective. Ordinary log
likelihood, information criteria and Wald covariance are unavailable
on that fit. An unweighted or unit-weight fit supports the usual
likelihood reports.

#### Simulate responses on the fitted rows

Reuse the retained Poisson `wide_fit` and `long_fit` above. Conditional
simulation keeps the fitted unit scores. Marginal simulation redraws
them for each replicate and is the default. Both languages use the fit's
stored measurements and, for grouped binomial fits, the stored trial
counts. Set `seed` to repeat the draws and `nsim` to choose how many to
return.

```r
wide_draws <- simulate(wide_fit, nsim = 3, seed = 4371, condition_on_RE = TRUE)
long_draws <- simulate(long_fit, nsim = 3, seed = 4371, condition_on_RE = FALSE)
```

```julia
wide_draws = simulate(wide_fit; nsim = 3, seed = 4371, condition_on_RE = true)
long_draws = simulate(long_fit; nsim = 3, seed = 4371, condition_on_RE = false)
```

Each column is one draw. Wide fits follow the input unit order and the
formula's response order within each unit. Long fits follow the input
row order. With `response = "include"`, the sampler consumes a draw for
each retained row, then marks unmeasured responses missing in the
output. With `"drop"`, unmeasured response rows are absent.

To match a seeded marginal draw across fits, use the same fitted unit
order and align the loading signs. In Julia, supply these through
`level_order` and `loading_signs`.

For these ordinary retained fits, fit the original formula again with
the new data when you need a refit.

#### Simulate counts on new rows

Reuse the stacked prediction rows. Both conditioning settings use fitted
unit scores for known units. Unknown or missing unit labels use the
response intercept. The count draws follow the incoming row order,
including repeated keys.

```r
fresh_wide_draws <- simulate(wide_fit, newdata = fresh_wide, nsim = 2, seed = 4371)
fresh_long_draws <- simulate(long_fit, newdata = fresh, nsim = 2, seed = 4371)
```

```julia
fresh_wide_draws = simulate(wide_fit; newdata = fresh, nsim = 2, seed = 4371)
fresh_long_draws = simulate(long_fit; newdata = fresh, nsim = 2, seed = 4371)
```

These calls return three rows and two draws. For a table with one row,
both packages put the draws in a single column. Each fresh grouped
binomial row needs its trial total in `weights` when the fitted totals
vary. Use a positive whole number for each total. Poisson ignores that
column. Supply a known response label for every fresh row.

#### Check ranks from simulated responses

Reuse the fitted Poisson models. A simulation-rank residual compares the
observed count with its simulated counts. These examples use fitted unit
scores and return normal-scale ranks for one response.

```r
wide_ranks <- residuals(wide_fit, type = "simulation_rank", nsim = 50,
                        seed = 4371, trait = "b")
long_ranks <- residuals(long_fit, type = "simulation_rank", nsim = 50,
                        seed = 4371, trait = "b")
```

```julia
wide_ranks = diagnostic_table(residuals(wide_fit; type = :simulation_rank,
                                        nsim = 50, seed = 4371, response = "b"))
long_ranks = diagnostic_table(residuals(long_fit; type = :simulation_rank,
                                        nsim = 50, seed = 4371, response = "b"))
```

The report keeps fitted-row numbers and marks unmeasured responses
`missing_response` when they were retained. Set `scale = "uniform"` in R or
`scale = :uniform` in Julia to read the fractional ranks. Both versions
restart the tie-breaking stream after selecting responses. Select the
response in the call when you need its own seeded report.

Use the same rank residuals in a normal Q–Q plot. Set the residual type
explicitly to request simulation ranks.

```r
wide_qq <- predictive_check(wide_fit, type = "rq_qq",
                            residual_type = "simulation_rank", nsim = 50, seed = 4371)
long_qq <- predictive_check(long_fit, type = "rq_qq",
                            residual_type = "simulation_rank", nsim = 50, seed = 4371)
```

```julia
wide_qq = predictive_check(wide_fit; type = :rq_qq,
                           residual_type = :simulation_rank, nsim = 50, seed = 4371)
long_qq = predictive_check(long_fit; type = :rq_qq,
                           residual_type = :simulation_rank, nsim = 50, seed = 4371)
```

The panels compare ordered residuals with normal quantiles. The plot
omits unmeasured responses. They remain in `diagnostic_table(wide_qq)`
and `diagnostic_table(long_qq)` in both packages when the fit retained them.

#### Grouped binomial training counts

For grouped binomial data, keep the successes and failures together in
the response formula. The wide table `trials_wide` has an `a`, `b`,
and `c` success column and matching `af`, `bf`, and `cf` failure columns.
The long table `trials_long` has `value` and `failure` columns and
identifies the same rows with `unit` and `response`.

```r
policy <- miss_control(response = "include")
wide_fit <- gllvmTMB(
  responses(a = cbind(a, af), b = cbind(b, bf), c = cbind(c, cf)) ~ 1,
  data = trials_wide, unit = "unit", family = binomial(), missing = policy
)
long_fit <- gllvmTMB(
  cbind(value, failure) ~ 0 + response,
  data = trials_long, response = "response", unit = "unit",
  family = binomial(), missing = policy
)
model.frame(wide_fit)
model.matrix(long_fit)
terms(long_fit)
```

```julia
policy = miss_control(response = "include")
wide_fit = gllvm(
    :(responses(a = cbind(a, af), b = cbind(b, bf), c = cbind(c, cf)) ~ 1),
    trials_wide; unit = :unit, family = Binomial(), keep_data = true,
    missing = policy,
)
long_fit = gllvm(
    :(cbind(value, failure) ~ 1), trials_long;
    response = :response, unit = :unit, family = Binomial(), K = 0,
    keep_data = true, missing = policy,
)
modelframe(wide_fit)
modelframe(long_fit; format = :r_table)
modelmatrix(long_fit)
terms(long_fit)
```

The native Julia frame returns separate count columns. With
`cbind(value, trials - value)` in long data, it keeps the original trial
totals. Use `format = :r_table` for a matrix of successes and failures
in either case. In both layouts the frame and design have one
row per complete, positive-trial pair. A zero success count with
positive trials stays in the frame. If either count is missing, that
pair is absent from the fitted training frame even under the include
policy. A retained Bernoulli fit with a single outcome column returns
one scalar measurement per row.

#### [Check grouped binomial residuals](@id check-grouped-binomial-residuals)

For the two grouped binomial fits above, compare the observed number
of successes with its fitted binomial distribution using that row's
trial total. Select response `a` before drawing the uniform values.
Unmeasured cells stay in the diagnostic table when the fit retains
them and are omitted from the Q–Q plot.

```r
wide_rq <- residuals(wide_fit, type = "randomized_quantile", trait = "a", seed = 4371)
long_rq <- residuals(long_fit, type = "randomized_quantile", trait = "a", seed = 4371)
head(diagnostic_table(wide_rq))
head(diagnostic_table(long_rq))
predictive_check(long_fit, type = "rq_qq", trait = "a", seed = 4371)
```

```julia
wide_rq = residuals(wide_fit; type = :randomized_quantile, response = "a", seed = 4371)
long_rq = residuals(long_fit; type = :randomized_quantile, response = "a", seed = 4371)
diagnostic_table(wide_rq)
diagnostic_table(long_rq)
predictive_check(long_fit; type = :rq_qq, response = "a", seed = 4371)
```

Use `scale = "uniform"` in R or `scale = :uniform` in Julia to
see the drawn probabilities. Each layout uses its own retained row
order for the seed. Compare fitted probabilities by unit and response
when the same measurements are sorted differently.

#### Read fixed-effect Wald intervals

Reuse `wide_fit` and `long_fit` from either the Poisson or grouped
binomial example above. Both layouts give one intercept per response.
The selector `"b_fix[1]"` requests the first fitted intercept on the
link scale. Check the covariance labels when comparing response order
across layouts.

```r
vcov(long_fit)
sqrt(diag(vcov(long_fit)))
confint(wide_fit, parm = "b_fix[1]", method = "wald")
confint(long_fit, parm = "b_fix[1]", method = "wald")
```

```julia
vcov(long_fit)
stderror(long_fit)
vcov(long_fit; format = :matrix)
confint(wide_fit; parm = "b_fix[1]", method = :wald, format = :matrix)
confint(long_fit; parm = "b_fix[1]", method = :wald, format = :matrix)
```

Julia's default covariance is a plain matrix for the fixed effects,
and `stderror(fit)` returns a vector in the same order. Use
`format = :matrix` on the covariance to label both axes with the
fitted design names. The same option on `confint` gives the labeled
two-column interval.

R defaults to a profile interval for this selector. Julia defaults to
Wald, so both examples spell out the method for comparison. Fit with
standard-error calculation enabled in R. In Julia the methods use the
saved measurements and, for grouped binomial, the saved trial totals.

#### NB1, NB2 and Gamma training data

The same accessors work on retained NB1, NB2 and Gamma fits with
separate response intercepts. This example uses Gamma outcomes in a
wide table `scalar_wide` with columns `unit`, `a`, `b` and `c`, or
a long table `scalar_long` with `unit`, `response` and `value`.

```r
policy <- miss_control(response = "include")
wide_fit <- gllvmTMB(
  responses(a, b, c) ~ 1,
  data = scalar_wide, unit = "unit", family = Gamma(link = "log"),
  missing = policy
)
long_fit <- gllvmTMB(
  value ~ 0 + response,
  data = scalar_long, response = "response", unit = "unit",
  family = Gamma(link = "log"), missing = policy
)
model.frame(wide_fit)
model.matrix(long_fit)
terms(long_fit)
```

```julia
policy = miss_control(response = "include")
wide_fit = gllvm(
    :(responses(a, b, c) ~ 1), scalar_wide;
    unit = :unit, family = Gamma(), disp_group = :response,
    keep_data = true, missing = policy,
)
long_fit = gllvm(
    @formula(value ~ 1), scalar_long;
    response = :response, unit = :unit, family = Gamma(), K = 0,
    disp_group = :response, keep_data = true, missing = policy,
)
modelframe(wide_fit)
modelmatrix(long_fit)
terms(long_fit)
```

Use `disp_group = :response` to match the pinned R Gamma fit's separate
shape parameters. Omit it to use the retained Julia fit's shared shape.
Either choice gives the same training design. For NB1 or NB2 count
data, replace `Gamma()` with `nbinom1()` or `nbinom2()` in
both languages and omit `disp_group` in Julia. The retained NB fits
already use a separate dispersion for each response. Measured zeros
stay in the NB frame. Unmeasured responses stay outside the frame
under either missing-response policy.

#### Beta training data

Supply proportions strictly between zero and one. Use `keep_data = true`
in Julia to inspect the measured frame, fixed design and terms. In these
examples, `proportions_wide` has columns `unit`, `a`, `b` and `c`.
The matching `proportions_long` has `unit`, `response` and `value`.

```r
policy <- miss_control(response = "include")
wide_beta <- gllvmTMB(
  responses(a, b, c) ~ 1,
  proportions_wide, unit = "unit", family = Beta(), missing = policy
)
long_beta <- gllvmTMB(
  value ~ 0 + response, proportions_long, response = "response",
  unit = "unit", family = Beta(), missing = policy
)
c(wide = nrow(model.frame(wide_beta)), long = nrow(model.matrix(long_beta)))
```

```julia
using GLLVModels
using Distributions: Beta

policy = miss_control(response = "include")
wide_beta = gllvm(
    :(responses(a, b, c) ~ 1), proportions_wide;
    unit = :unit, family = Beta(), keep_data = true, missing = policy,
)
long_beta = gllvm(
    @formula(value ~ 1), proportions_long;
    response = :response, unit = :unit, family = Beta(), K = 0,
    keep_data = true, missing = policy,
)
(length(modelframe(wide_beta).value), size(modelmatrix(long_beta), 1))
```

The training design has one row per measured proportion. `response =
"include"` keeps unmeasured positions in the fitted prediction grid.

#### [Check exact residuals for retained grouped responses](@id check-retained-grouped-exact-residuals)

Use the family CDF to check the fitted conditional distribution. NB1
and NB2 draw a uniform value between the lower and upper count CDFs.
Gamma and Beta use the CDF value at the observed response. The Q–Q
plot omits unmeasured responses and the residual table retains their
positions when requested.

This example uses the [proportion data](assets/beta-proportions.csv),
using responses `a`, `b` and `c` and setting one outcome to missing. Both layouts model separate Beta
location and precision by response.

```r
library(gllvmTMB)
long <- read.csv("beta-proportions.csv")
long <- long[long$response %in% c("a", "b", "c"), ]
long$value[1] <- NA
wide <- reshape(long, idvar = "unit", timevar = "response", direction = "wide")
names(wide) <- sub("^value[.]", "", names(wide))
policy <- miss_control(response = "include")
wide_fit <- gllvmTMB(responses(a, b, c) ~ 1, wide, unit = "unit",
                     family = Beta(), missing = policy)
long_fit <- gllvmTMB(value ~ 0 + response, long, response = "response",
                     unit = "unit", family = Beta(), missing = policy)
wide_rq <- diagnostic_table(residuals(wide_fit, trait = "a", scale = "uniform"))
long_rq <- diagnostic_table(residuals(long_fit, trait = "a", scale = "uniform"))
predictive_check(long_fit, trait = "a", type = "rq_qq")
```

```julia
using DelimitedFiles, GLLVModels
using Distributions: Beta

rows = readdlm("beta-proportions.csv", ',', Any; skipstart = 1)
rows = rows[in.(rows[:, 2], Ref(("a", "b", "c"))), :]
unit = Int.(rows[:, 1])
response = String.(rows[:, 2])
value = Union{Missing,Float64}[Float64(x) for x in rows[:, 3]]
value[1] = missing
long = (; unit, response, value)
wide = (; unit = unit[response .== "a"], a = value[response .== "a"],
         b = value[response .== "b"], c = value[response .== "c"])
policy = miss_control(response = "include")
wide_fit = gllvm(:(responses(a, b, c) ~ 1), wide; unit = :unit,
                 family = Beta(), keep_data = true, missing = policy)
long_fit = gllvm(@formula(value ~ 1), long; K = 0, response = :response,
                 unit = :unit, family = Beta(), keep_data = true, missing = policy)
wide_rq = diagnostic_table(residuals(wide_fit; type = :randomized_quantile,
                                     response = "a", scale = :uniform))
long_rq = diagnostic_table(residuals(long_fit; type = :randomized_quantile,
                                     response = "a", scale = :uniform))
predictive_check(long_fit; response = "a", type = :rq_qq)
```

For the grouped Gamma or negative-binomial fits above, use the same
`residuals` and `predictive_check` calls. Use a seed for repeatable
randomization with NB1 or NB2. The default Q–Q scale is normal.

#### [Simulate grouped responses on new rows](@id simulate-retained-grouped-fresh-rows)

Reuse the paired Beta fits above. A fresh draw uses the fitted
conditional mean and precision for the named response. Unseen or
missing units use the fixed mean. A repeated key still receives a
separate observation draw.

```r
fresh <- data.frame(unit = c(5L, 999L, NA_integer_, 5L), response = c("a", "b", "c", "a"))
fresh_wide <- setNames(fresh, c("unit", "trait"))
wide_draws <- simulate(wide_fit, newdata = fresh_wide, nsim = 5, seed = 621)
long_draws <- simulate(long_fit, newdata = fresh, nsim = 5, seed = 621)
```

```julia
fresh = (; unit = [5, 999, missing, 5], response = ["a", "b", "c", "a"])
wide_draws = simulate(wide_fit; newdata = fresh, nsim = 5, seed = 621)
long_draws = simulate(long_fit; newdata = fresh, nsim = 5, seed = 621)
```

Use the same call for retained NB1, NB2 and Gamma fits. NB1 uses its
fitted dispersion with the fresh mean, NB2 uses the fitted size, and
Gamma uses the fitted shape. The R wide prediction table uses the
synthetic `trait` field. Julia accepts `response` in both layouts.
Each matrix follows the input row order, with one column per draw.
For a one-row table both packages put the draws in a single column.

#### Latent scores on retained fits

Use a unit latent term to obtain one score per unit. These Gamma
examples use the same wide and long tables as above.

```r
wide_latent <- gllvmTMB(
  responses(c, b, a) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  data = scalar_wide, unit = "unit", family = Gamma(link = "log"),
  missing = policy
)
long_latent <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
  data = scalar_long, response = "response", unit = "unit",
  family = Gamma(link = "log"), missing = policy
)
getLV(wide_latent)
getLoadings(long_latent, rotate = "varimax")
getLV(long_latent, rotate = "varimax")
getLV(long_latent, se = TRUE)
```

```julia
wide_latent = gllvm(
    :(responses(c, b, a) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    scalar_wide; unit = :unit, family = Gamma(), disp_group = :response,
    keep_data = true, missing = policy,
)
long_latent = gllvm(
    @formula(value ~ 1), scalar_long;
    response = :response, unit = :unit, family = Gamma(), K = 1,
    disp_group = :response, keep_data = true, missing = policy,
)
getLV(wide_latent)
getLoadings(long_latent; rotate = :varimax)
getLV(long_latent; rotate = :varimax)
getLV(long_latent; se = true)
```

The checked Poisson, grouped binomial, NB1 and Gamma fits return score
rows in unit order. A wholly unmeasured unit has a zero score under
`response = "include"`. With `"drop"`, it is absent from the wide
score matrix and retains a zero score in the long score matrix. Supply
`level_order` in Julia for a declared reference factor order. Use the
same rotation in both extractors so that multiplying the scores by the
transpose of the loadings preserves the fitted latent contribution.
The checked rank-two NB2 fit also preserves that contribution under
varimax and promax.

Use unrotated scores to request marginal standard errors. These
include both conditional score uncertainty and uncertainty in the
fitted parameters. An entirely unmeasured retained unit has score
zero and standard error one on the checked interior fits. When
the fitted information cannot support Wald inference, Julia keeps
the point scores and reports unavailable standard errors.

### Replay a Gaussian prior-table fit

R's `update(fit, data = revised_long)` reuses the prior table and other
saved fitting arguments. For the corresponding long Julia fit, set
`K = 0` and `keep_data = true` when fitting with `priors`. Then call
`update(fit; data = revised_long)`. The prior table still applies.
Use `evaluate = false` to inspect the saved Julia refit expression.

For a response-specific intercept prior, use the fitted coefficient
name in each package. In this example R targets `responsea` and Julia
targets `a::(Intercept)`. Both target the mean of response `a`.

```julia
priors = (
    prior = ["normal(0,0.6)"],
    class = ["fixef"], dpar = ["mu"],
    coef = ["a::(Intercept)"],
    scale = ["link"],
)
prior_fit = gllvm(
    @formula(value ~ 1), long_data;
    K = 0, response = :response,
    unit = :unit, priors, keep_data = true,
)
revised_long = merge(long_data, (; value = long_data.value .+ 0.05))
revised_fit = update(prior_fit; data = revised_long)
```

Ordinary Gaussian fits can retain a measured frame with `keep_data`.
Refit those from the original formula and data. Temporal replay uses
the temporal fit's own saved call.

### [Fit and predict a Poisson model](@id fit-and-predict-a-wide-poisson-model)

For complete counts with one row per unit, set the family and request a
latent term without response-specific unit variance.

```r
fit <- gllvmTMB(
  responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  data = counts, unit = "unit", family = poisson(), engine = "tmb"
)
predict(fit, type = "response", re_form = ~.)
```

```julia
using GLLVModels, Distributions

fit = gllvm(
    :(responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    counts; unit = :unit, family = Poisson(),
)
Y = permutedims(hcat(counts.a, counts.b, counts.c, counts.d))
predict(fit, Y; type = :response, modes = :training)
```

Both calls request expected counts conditional on the fitted latent
modes. R returns rows keyed by unit and response. Julia returns a
response-by-unit matrix in the order supplied at fitting. The Poisson
diagnostics below use the original fitted units.

In either fitting call, add `weights = case_weight` to assign one weight
per row of `counts`. Keep the vector in the same order as the table.
Each weight multiplies the conditional log density for all responses
at that unit. Conditional point predictions remain available. Ordinary
likelihood criteria require unit weights. Use `nobs(fit, Y)` in Julia
and `nobs(fit)` in R on the fitted data.

For a table with one row per unit and response, stack the same four
count columns. In R, include the response indicator in both the mean
and latent terms. In Julia, the long formula supplies the response
column separately and uses `K = 1` to request one latent axis.

```r
labels <- c("a", "b", "c", "d")
long_counts <- data.frame(
  unit = rep(counts$unit, times = length(labels)),
  response = rep(labels, each = nrow(counts)),
  value = unlist(counts[labels], use.names = FALSE)
)
long_fit <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
  data = long_counts, response = "response", unit = "unit",
  family = poisson(), engine = "tmb"
)
long_prediction <- predict(long_fit, type = "response", re_form = ~.)
```

```julia
using StatsModels

labels = ["a", "b", "c", "d"]
long_counts = (;
    unit = repeat(counts.unit; outer = length(labels)),
    response = repeat(labels; inner = length(counts.unit)),
    value = vec(permutedims(Y)),
)
long_fit = gllvm(
    @formula(value ~ 1), long_counts;
    response = :response, unit = :unit, family = Poisson(), K = 1,
)
long_prediction = predict(long_fit, Y; type = :response, modes = :training)
```

Compare the predictions by unit and response. For the Julia matrix,
the long fit orders both labels, so the matrix above assumes that
`counts.unit` is sorted and that its response rows are in `labels` order.

### [Check Poisson residuals and count frequencies](@id check-poisson-diagnostics)

Continue with either Poisson fit above. The Q–Q plot draws conditional
randomized residuals. A rootogram compares the square roots of observed
and simulated bin frequencies by response.

```r
rq <- residuals(fit, type = "randomized_quantile", seed = 92)
rows <- diagnostic_table(rq)
qq <- predictive_check(fit, type = "rq_qq", seed = 92)
root <- predictive_check(fit, type = "rootogram", nsim = 400, seed = 92,
                         max_count = 8)
bins <- diagnostic_table(root)
```

```julia
labels = ["a", "b", "c", "d"]
rq = residuals(fit; y = Y, response_names = labels, type = :randomized_quantile,
               seed = 92)
rows = diagnostic_table(rq)
qq = predictive_check(fit; y = Y, response_names = labels, type = :rq_qq, seed = 92)
root = predictive_check(fit; y = Y, response_names = labels, type = :rootogram,
                        nsim = 400, seed = 92, max_count = 8)
bins = diagnostic_table(root)
```

For long input, use the same diagnostic calls with `long_fit`.

```r
long_qq <- predictive_check(long_fit, type = "rq_qq", seed = 92)
long_root <- predictive_check(long_fit, type = "rootogram", nsim = 400,
                              seed = 92, max_count = 8)
long_bins <- diagnostic_table(long_root)
```

```julia
long_qq = predictive_check(long_fit; y = Y, response_names = labels, type = :rq_qq, seed = 92)
long_root = predictive_check(long_fit; y = Y, response_names = labels, type = :rootogram,
                             nsim = 400, seed = 92, max_count = 8)
long_bins = diagnostic_table(long_root)
```

In R, the two layouts can assign the seeded draws to cells in a different
order. When comparing residual tables across layouts, match by unit and
response before comparing the fitted CDF bounds. The observed rootogram
bin counts agree for these inputs.

Pass the fitted response matrix as the Julia keyword `y`. Its columns
are in fitted unit order. The residual report numbers its cells down each
column. Both engines estimate conditional expected frequencies with their
own random streams. The seed makes the draws repeatable within each engine.
The final bin pools counts above eight. Use `condition_on_RE = FALSE` in R
or `condition_on_RE = false` in Julia to simulate new latent scores.
The positional Julia calls `residuals(fit, Y)` and `predictive_check(fit, Y)`
still return the residual matrix and simulation summary.

### [Fit zero-inflated responses](@id fit-wide-zero-inflated)

Use a table with one row per `unit` and complete counts. The Poisson and
NB2 fits use count columns. The binomial example pairs each success column
with its failure column. All three models use one latent variable for
the count process and a separate structural-zero probability per response.

```r
form <- responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)
poisson_fit <- gllvmTMB(form, poisson_data, unit = "unit",
                      family = zi_poisson(link = "log"), control = gllvmTMBcontrol(se = FALSE))
nb_fit <- gllvmTMB(form, nb_data, unit = "unit",
                  family = zi_nbinom2(link = log), control = gllvmTMBcontrol(se = FALSE))
binomial_fit <- gllvmTMB(
  responses(a = cbind(a, af), b = cbind(b, bf), c = cbind(c, cf)) ~
    1 + latent(1 | unit, d = 1, unique = FALSE),
  binomial_data, unit = "unit", family = zi_binomial(link = "logit"),
  control = gllvmTMBcontrol(se = FALSE)
)
```

```julia
using GLLVModels

form = :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false))
poisson_fit = gllvm(form, poisson_data; unit = :unit, family = zi_poisson(link = "log"))
nb_fit = gllvm(form, nb_data; unit = :unit, family = zi_nbinom2(link = :log))
binomial_fit = gllvm(
    :(responses(a = cbind(a, af), b = cbind(b, bf), c = cbind(c, cf)) ~
        1 + latent(1 | unit, d = 1, unique = false)),
    binomial_data; unit = :unit, family = zi_binomial(link = "logit"),
)
```

In long R data, use one row per unit and response. The long
binomial formula keeps the two count columns together.

```r
response_cols <- c("a", "b", "c")
to_long <- function(wide) {
  do.call(rbind, lapply(response_cols, function(name) {
    data.frame(unit = wide$unit,
               response = factor(name, levels = response_cols),
               value = wide[[name]])
  }))
}
poisson_long <- to_long(poisson_data)
nb_long <- to_long(nb_data)
binomial_long <- to_long(binomial_data)
binomial_long$failures <- unlist(binomial_data[paste0(response_cols, "f")], use.names = FALSE)

count_form_long <- value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE)
poisson_fit_long <- gllvmTMB(count_form_long, poisson_long, response = "response", unit = "unit",
                            family = zi_poisson(link = "log"), control = gllvmTMBcontrol(se = FALSE))
nb_fit_long <- gllvmTMB(count_form_long, nb_long, response = "response", unit = "unit",
                        family = zi_nbinom2(link = "log"), control = gllvmTMBcontrol(se = FALSE))
binomial_fit_long <- gllvmTMB(
  cbind(value, failures) ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
  binomial_long, response = "response", unit = "unit", family = zi_binomial(link = "logit"),
  control = gllvmTMBcontrol(se = FALSE)
)
```

In Julia, give the long formula the same complete count grid
with its response and unit keys. The grouped binomial formula
keeps both count columns together.

```julia
function to_long(wide)
    return (;
        unit = repeat(wide.unit, 3),
        response = repeat(["a", "b", "c"]; inner = length(wide.unit)),
        value = vcat(wide.a, wide.b, wide.c),
    )
end
poisson_long = to_long(poisson_data)
nb_long = to_long(nb_data)
binomial_long = to_long(binomial_data)
binomial_long = (; binomial_long..., failures = vcat(binomial_data.af, binomial_data.bf, binomial_data.cf))

poisson_fit_long = gllvm(@formula(value ~ 1), poisson_long;
                        K = 1, response = :response, unit = :unit, family = zi_poisson())
nb_fit_long = gllvm(@formula(value ~ 1), nb_long;
                    K = 1, response = :response, unit = :unit, family = zi_nbinom2())

binomial_fit_long = gllvm(
    :(cbind(value, failures) ~ 1), binomial_long;
    K = 1, response = :response, unit = :unit, family = zi_binomial(),
)
```

Julia accepts the link names used by R as strings or symbols. The fitted
count component uses a log link for Poisson and NB2 and a logit link for
binomial. Both packages check the link against the family when fitting.
Use grouped counts for zero-inflated binomial responses so the success
probability and the structural-zero probability can be identified.

### [Inspect zero-inflated count designs](@id zi-training-design)

Use the wide and long count fits from the
[zero-inflated fitting examples](#fit-wide-zero-inflated).
Each design column corresponds to one fitted count intercept.
The rows identify which response each observation belongs to.

```r
wide_design <- model.matrix(poisson_fit)
long_design <- model.matrix(poisson_fit_long)
wide_frame <- model.frame(binomial_fit)
long_frame <- model.frame(binomial_fit_long)
long_terms <- terms(binomial_fit_long)
long_cutpoints <- extract_cutpoints(binomial_fit_long, quiet = TRUE)
fits <- list(poisson_fit, nb_fit, binomial_fit,
             poisson_fit_long, nb_fit_long, binomial_fit_long)
counts <- cbind(cells = vapply(fits, nobs, integer(1)),
                residual_df = vapply(fits, df.residual, numeric(1)))
```

```julia
wide_design = modelmatrix(poisson_fit)
long_design = modelmatrix(poisson_fit_long)
wide_frame = modelframe(binomial_fit)
long_frame = modelframe(binomial_fit_long)
long_terms = terms(binomial_fit_long)
long_cutpoints = extract_cutpoints(binomial_fit_long; format = :r, quiet = true)
fits = (poisson_fit, nb_fit, binomial_fit,
        poisson_fit_long, nb_fit_long, binomial_fit_long)
counts = (; cells = nobs.(fits), residual_df = dof_residual.(fits))
```

Julia returns the numeric matrix in fitted response order, with one
row per response within each fitted unit. R's column names may use
the synthetic wide response label or the name in the long formula.
The residual count subtracts all free fitted coordinates, including the
structural-zero intercepts, loadings, and NB2 dispersion where applicable.
The grouped binomial frame in Julia has separate count columns. Use
`modelframe(fit; format = :r_table)` for a single two-column matrix of
successes and failures, as in R. In both packages the long count-pair formula
requires positive trial totals. Julia also accepts a single success column
with a separate response-by-unit `trials` matrix. On that route a zero-trial
cell remains in the design and observation count and contributes no
binomial information. None of the three zero-inflated count families
has ordinal thresholds. Both packages return a typed empty table for
the cutpoint call shown above.

### [Read zero-inflated binomial probabilities](@id predict-zi-training)

Use the same grouped binomial data and complete training grid as in the
[zero-inflated fitting examples](@ref fit-wide-zero-inflated). Here `Y` contains the original successes with responses
in rows and units in columns. The fit retains the corresponding trials.

```r
fit <- gllvmTMB(
  responses(a = cbind(a, af), b = cbind(b, bf), c = cbind(c, cf)) ~
    1 + latent(1 | unit, d = 1, unique = FALSE),
  binomial_data, unit = "unit", family = zi_binomial(link = "logit"),
  control = gllvmTMBcontrol(se = FALSE)
)
probability <- predict(fit, type = "response")
fixed_probability <- predict(fit, type = "response", re_form = ~0)
```

```julia
using GLLVModels

fit = gllvm(
    :(responses(a = cbind(a, af), b = cbind(b, bf), c = cbind(c, cf)) ~
        1 + latent(1 | unit, d = 1, unique = false)),
    binomial_data; unit = :unit, family = zi_binomial(link = "logit"),
)
labels = (; response_names = ["a", "b", "c"], unit_names = binomial_data.unit)
probability = predict(fit; y = Y, rule = :gllvmtmb, type = :response, format = :r_table, labels...)
fixed_probability = predict(
    fit; y = Y, rule = :gllvmtmb, type = :response, re_form = :zero, format = :r_table, labels...,
)
expected_successes = predict(fit, Y)
```

For the long fit, use the same trial probabilities. In Julia,
map each long row back to its response-by-unit matrix index.

```r
probability_long <- predict(binomial_fit_long, type = "response")
fixed_probability_long <- predict(binomial_fit_long, type = "response", re_form = ~0)
```

```julia
response_ids = Dict(name => i for (i, name) in enumerate(labels.response_names))
unit_ids = Dict(id => i for (i, id) in enumerate(labels.unit_names))
row_order = [LinearIndices(Y)[response_ids[name], unit_ids[id]]
             for (name, id) in zip(binomial_long.response, binomial_long.unit)]
probability_long = predict(
    binomial_fit_long; y = Y, rule = :gllvmtmb, type = :response,
    format = :table, row_order, labels...,
)
fixed_probability_long = predict(
    binomial_fit_long; y = Y, rule = :gllvmtmb, type = :response, re_form = :zero,
    format = :table, row_order, labels...,
)
```

The explicit R rule reports success probability including structural zeros.
The ordinary Julia call reports the corresponding expected successes and
uses the retained trial counts. Use `format = :table` for a column named
`response`. To reproduce an original long table's row order, pass
`row_order` as a permutation of the response-by-unit grid's column-major indices.

The R rule defaults to the link scale for `predict` and to the response
scale for `fitted`. Use `format = :r_vector` for the fitted values in R
row order. On a grouped binomial grid, R-format tables and vectors under
the R rule omit zero-trial cells. Julia matrices keep the full grid.

### [Predict zero-inflated responses for new rows](@id predict-zi-newdata)

Continue with either grouped-binomial fit. The prediction data
need the fitted unit column and one label per requested response.
The R naming candidate and Julia both accept `response` here. The
pinned R release uses `trait` for the same column. Existing tables
using `trait` continue to work in both packages.

```r
fresh <- data.frame(unit = c("4", "new-unit", "1"), response = c("a", "a", "c"))
fresh_probability <- predict(fit, newdata = fresh, type = "response")
fresh_fixed <- predict(fit, newdata = fresh, type = "response", re_form = ~0)
```

```julia
fresh = (; unit = ["4", "new-unit", "1"], response = ["a", "a", "c"])
fresh_probability = predict(fit; newdata = fresh, rule = :gllvmtmb, type = :response)
fresh_fixed = predict(
    fit; newdata = fresh, rule = :gllvmtmb, type = :response, re_form = :zero,
)
```

Use the same three fresh rows with the long fit.

```r
fresh_probability_long <- predict(binomial_fit_long, newdata = fresh, type = "response")
fresh_fixed_long <- predict(binomial_fit_long, newdata = fresh, type = "response", re_form = ~0)
```

```julia
fresh_probability_long = predict(binomial_fit_long; newdata = fresh, rule = :gllvmtmb, type = :response)
fresh_fixed_long = predict(
    binomial_fit_long; newdata = fresh, rule = :gllvmtmb, type = :response, re_form = :zero,
)
```

Both examples return the rows in the order requested. The first and
third rows use the fitted unit modes. The unseen unit in the second
row uses fixed effects. Use `re_form` as shown to use fixed effects
for every row. An unseen response raises an error. For this model the
reported probability is per trial, so the prediction table does not
need a trials column.

### [Check seeded zero-inflated quantile residuals](@id zi-quantile-residuals)

Continue with the grouped binomial fit above. Select response `b` and
compare the seeded uniform-scale residuals on the conditional fitted model.

```r
report <- residuals(fit, type = "randomized_quantile", scale = "uniform",
                    trait = "b", seed = 928L)
```

```julia
report = residuals(fit; rule = :gllvmtmb, type = :randomized_quantile,
                   scale = :uniform, response = "b", seed = 928)
rows = diagnostic_table(report)
```

On long data, retain the input row order before selecting response `b`.

```r
report_long <- residuals(binomial_fit_long, type = "randomized_quantile",
                         scale = "uniform", trait = "b", seed = 928L)
```

```julia
report_long = residuals(
    binomial_fit_long; y = Y, rule = :gllvmtmb, type = :randomized_quantile,
    scale = :uniform, response = "b", seed = 928, row_order,
    response_names = labels.response_names,
)
rows_long = diagnostic_table(report_long)
```

The table contains the fitted row number, response label, observed count,
and CDF bounds. The seed starts with the selected rows. Extracting the
same response from an all-response report uses a different sequence of
draws. Omit `scale` for normal quantiles. Wide grouped-binomial cells
with zero trials are omitted and use no random draw. Julia's positional
`residuals(fit, Y)` still returns its usual matrix.

### [Simulate zero-inflated counts and check ranks](@id zi-simulate-ranks)

Continue with the same grouped-binomial fit. Hold the fitted latent
scores fixed for both the simulated counts and the rank report.

```r
draws <- simulate(fit, nsim = 3L, seed = 928L, condition_on_RE = TRUE)
rank_report <- residuals(
  fit, type = "simulation_rank", nsim = 3L, seed = 928L,
  scale = "uniform", trait = "b", condition_on_RE = TRUE
)
```

```julia
draws = simulate(fit; rule = :gllvmtmb, nsim = 3, seed = 928, condition_on_RE = true)
rank_report = residuals(
    fit; rule = :gllvmtmb, type = :simulation_rank, nsim = 3, seed = 928,
    scale = :uniform, response = "b", condition_on_RE = true,
)
ranks = diagnostic_table(rank_report)
```

For the long fit, use the original row order for the seed stream.

```r
draws_long <- simulate(binomial_fit_long, nsim = 3L, seed = 928L, condition_on_RE = TRUE)
rank_report_long <- residuals(
  binomial_fit_long, type = "simulation_rank", nsim = 3L, seed = 928L,
  scale = "uniform", trait = "b", condition_on_RE = TRUE
)
```

```julia
draws_long = simulate(
    binomial_fit_long; y = Y, rule = :gllvmtmb, nsim = 3, seed = 928,
    condition_on_RE = true, row_order,
)
rank_report_long = residuals(
    binomial_fit_long; y = Y, rule = :gllvmtmb, type = :simulation_rank,
    nsim = 3, seed = 928, scale = :uniform, response = "b", condition_on_RE = true,
    row_order, response_names = labels.response_names,
)
ranks_long = diagnostic_table(rank_report_long)
```

Both simulation matrices have one row per fitted measurement and one
column per draw. The simulation default redraws unit scores. The rank
report defaults to conditioning on the fitted scores and, if a seed
is supplied, uses the next seed to randomize ties. Use more than three
draws for an applied diagnostic. The small example makes the row and
draw order easy to check. For seeded marginal comparisons where R's
fitted unit levels follow a different order, Julia's `unit_order`
maps those levels to columns in the training matrix. The native Julia
call `simulate(fit, n)` draws a response-by-unit matrix.

### [Fit and predict binomial trial counts](@id fit-and-predict-wide-binomial-trial-counts)

Use one row per unit. A plain response column such as `screen` contains
one 0/1 measurement per unit. In a grouped response, each pair contains
the number of successes and failures. The optional name of a pair
labels that response in the formula.

```r
fit <- gllvmTMB(
  responses(screen, a = cbind(a_success, a_failure),
            b = cbind(b_success, b_trials - b_success)) ~
    1 + latent(1 | unit, d = 1, unique = FALSE),
  data = counts, unit = "unit", family = binomial()
)
predict(fit, type = "response")
```

```julia
using GLLVModels, Distributions

fit = gllvm(
    :(responses(screen, a = cbind(a_success, a_failure),
                b = cbind(b_success, b_trials - b_success)) ~
      1 + latent(1 | unit, d = 1, unique = false)),
    counts; unit = :unit, family = Binomial(),
)
Y = permutedims(hcat(counts.screen, counts.a_success, counts.b_success))
N = permutedims(hcat(ones(Int, length(counts.unit)),
                     counts.a_success .+ counts.a_failure, counts.b_trials))
predict(fit, Y; N, type = :response, modes = :training)
```

The example constructs the post-fit matrices for complete data. For an
unmeasured cell, or a pair with zero trials, put zero at that position in
both Julia matrices. Pass `mask = N .> 0` to prediction, residuals and
`nobs`. Julia returns a response-by-unit grid. Use `residuals(fit, Y; N, mask)[mask]`
to select measured residuals. R's default missing-response policy reports
rows for the measured cells.

To fit the same complete data in long form, use a common successes
column and a common failures column. For the one-trial `screen` response,
the number of failures is `1 - screen`.

```r
labels <- c("screen", "a", "b")
long_counts <- data.frame(
  unit = rep(counts$unit, times = length(labels)),
  response = rep(labels, each = nrow(counts)),
  successes = c(counts$screen, counts$a_success, counts$b_success),
  failures = c(1L - counts$screen, counts$a_failure, counts$b_trials - counts$b_success)
)
long_fit <- gllvmTMB(
  cbind(successes, failures) ~ 0 + response +
    latent(0 + response | unit, d = 1, unique = FALSE),
  data = long_counts, response = "response", unit = "unit", family = binomial()
)
long_probability <- predict(long_fit, type = "response")
```

```julia
labels = ["screen", "a", "b"]
long_counts = (;
    unit = repeat(counts.unit; outer = length(labels)),
    response = repeat(labels; inner = length(counts.unit)),
    successes = vec(permutedims(Y)),
    failures = vec(permutedims(N .- Y)),
)
long_fit = gllvm(
    :(cbind(successes, failures) ~ 1), long_counts;
    response = :response, unit = :unit, family = Binomial(), K = 1, keep_data = true,
)
long_probability = predict(long_fit; type = :response, format = :r_table)
```

Both predictions report the probability of success per trial. Match the
two tables by unit and response. Julia's `:r_table` format calls the
response column `trait`. In the Julia long call, `keep_data = true`
retains the counts and trials for prediction. The complete-data example
requires a positive trial total on every row.

### Fit positive counts and exponential responses

Select the measured columns with `responses(...)` in wide data. In
long data, use the `response` and `unit` columns to label each measurement.
Both layouts fit
one intercept per response without a latent axis. The exponential
family models positive continuous measurements. The zero-truncated
Poisson family models positive whole counts.

```r
library(gllvmTMB)
n <- 96L
u <- (seq_len(n) - 0.5) / n
counts <- data.frame(
  unit = seq_len(n),
  a = rep(c(1, 2, 2, 3, 4, 5), n / 6L),
  b = rep(c(1, 1, 1, 2, 3, 4), n / 6L)
)
duration <- data.frame(
  unit = seq_len(n),
  a = qexp(u, rate = 0.7),
  b = qexp(rev(u), rate = 1.2)
)
count_fit <- gllvmTMB(
  responses(a, b) ~ 1, counts,
  unit = "unit", family = truncated_poisson()
)
duration_fit <- gllvmTMB(
  responses(a, b) ~ 1, duration,
  unit = "unit", family = exponential()
)
rate <- predict(count_fit, type = "response")$est
positive_mean <- rate / (-expm1(-rate))

to_long <- function(wide) {
  stacked <- stack(wide[c("a", "b")])
  data.frame(unit = rep(wide$unit, 2L), response = stacked$ind, value = stacked$values)
}
count_long <- gllvmTMB(
  value ~ 0 + response, to_long(counts),
  response = "response", unit = "unit", family = truncated_poisson()
)
duration_long <- gllvmTMB(
  value ~ 0 + response, to_long(duration),
  response = "response", unit = "unit", family = exponential()
)
```

```julia
using GLLVModels
n = 96
u = (collect(1:n) .- 0.5) ./ n
counts = (
    unit = 1:n,
    a = repeat([1, 2, 2, 3, 4, 5], n ÷ 6),
    b = repeat([1, 1, 1, 2, 3, 4], n ÷ 6),
)
duration = (
    unit = 1:n,
    a = -log1p.(-u) ./ 0.7,
    b = -log1p.(-reverse(u)) ./ 1.2,
)
count_fit = gllvm(
    :(responses(a, b) ~ 1), counts;
    unit = :unit, family = truncated_poisson(),
)
duration_fit = gllvm(
    :(responses(a, b) ~ 1), duration;
    unit = :unit, family = exponential(),
)
Y = permutedims(hcat(counts.a, counts.b))
rate = predict(count_fit, Y; type = :response)
positive_mean = predict(count_fit, Y; type = :mean)

to_long(wide) = (
    unit = repeat(wide.unit, 2),
    response = repeat(["a", "b"]; inner = length(wide.unit)),
    value = vcat(wide.a, wide.b),
)
count_long = gllvm(@formula(value ~ 1), to_long(counts);
                   K = 0, response = :response, unit = :unit, family = truncated_poisson())
duration_long = gllvm(@formula(value ~ 1), to_long(duration);
                      K = 0, response = :response, unit = :unit, family = exponential())
```

For the truncated fit, `type = "response"` in R and
`type = :response` in Julia both give the underlying Poisson rate.
The positive-count mean answers a different question. It is the
mean among units with at least one count.

For a shared latent axis add `latent(1 | unit, d = 1, unique = false)`.
The checked wide fits allow missing measurements while keeping the
same fitted units. For the zero-truncated Poisson fit, an R formula
offset is supplied as the Julia `offset` argument.

### Fit positive counts with response-specific dispersion

Use a zero-truncated negative binomial when counts are observed only
above zero and the underlying Poisson variance is too restrictive.
These calls fit an intercept and a dispersion for each response.

```r
library(gllvmTMB)
n <- 120L
u <- (seq_len(n) - 0.5) / n
positive_counts <- function(mu, size) {
  p0 <- dnbinom(0, mu = mu, size = size)
  qnbinom(p0 + (1 - p0) * u, mu = mu, size = size)
}
counts <- data.frame(
  unit = seq_len(n),
  a = positive_counts(2.5, 1.3),
  b = rev(positive_counts(7, 4.5))
)
count_fit <- gllvmTMB(
  responses(a, b) ~ 1, counts,
  unit = "unit", family = truncated_nbinom2()
)
rate <- predict(count_fit, type = "response")$est
```

```julia
using GLLVModels, Distributions
n = 120
u = (collect(1:n) .- 0.5) ./ n
function positive_counts(mu, size)
    distribution = NegativeBinomial(size, size / (size + mu))
    p0 = pdf(distribution, 0)
    return quantile.(Ref(distribution), p0 .+ (1 - p0) .* u)
end
counts = (
    unit = 1:n,
    a = positive_counts(2.5, 1.3),
    b = reverse(positive_counts(7, 4.5)),
)
count_fit = gllvm(
    :(responses(a, b) ~ 1), counts;
    unit = :unit, family = truncated_nbinom2(),
)
Y = permutedims(hcat(counts.a, counts.b))
rate = predict(count_fit, Y; type = :response)
positive_mean = predict(count_fit, Y; type = :mean)
```

Both response-scale calls report the underlying NB2 mean. Julia's
`type = :mean` reports the mean of the positive counts. For a
shared dispersion in the quoted Julia call, add `disp_group = nothing`.
The long Julia formula already defaults to a shared dispersion. Use
`disp_group = :response` there to fit one dispersion per response, as in R.
Existing `gllvm` calls with `disp_group = :species` use the same model.
Use the new spelling in ordinary quoted wide and intercept-only
formula calls that support per-response dispersion.

The same positive counts can be stacked into one measured column.
Request response-specific dispersion explicitly in the Julia long fit.

```r
long_counts <- data.frame(
  unit = rep(counts$unit, times = 2L),
  response = rep(c("a", "b"), each = nrow(counts)),
  value = c(counts$a, counts$b)
)
long_fit <- gllvmTMB(
  value ~ 0 + response, long_counts, response = "response",
  unit = "unit", family = truncated_nbinom2()
)
long_rate <- predict(long_fit, type = "response")
```

```julia
using StatsModels

long_counts = (;
    unit = repeat(counts.unit; outer = 2),
    response = repeat(["a", "b"]; inner = length(counts.unit)),
    value = vec(permutedims(Y)),
)
long_fit = gllvm(
    @formula(value ~ 1), long_counts;
    response = :response, unit = :unit, family = truncated_nbinom2(),
    K = 0, disp_group = :response,
)
long_rate = predict(long_fit, Y; type = :response)
```

Compare the underlying means by unit and response. In the Julia matrix
the rows are `a` and `b`, and the columns follow the sorted unit labels.

### Fit censored counts and lognormal durations

Use a long table for right-censored counts. A row with `flag = 1` records
a count at least as large as the reported limit. A row with `flag = 0`
records the exact count, including zero. The long layout preserves a
measured zero and its censoring flag together. R reserves wide
`cbind(...)` response pairs for binomial-type families. The lognormal
example fits one intercept per response in either layout.

```r
library(gllvmTMB)
n <- 100L
u <- (seq_len(n) - 0.5) / n
true_count <- c(qpois(u, 3), qpois(rev(u), 5.4))
limit <- rep(c(4L, 6L), each = n)
counts <- data.frame(
  unit = rep(seq_len(n), 2L),
  response = rep(c("a", "b"), each = n),
  value = pmin(true_count, limit),
  flag = as.integer(true_count >= limit)
)
count_fit <- gllvmTMB(
  cbind(value, flag) ~ 0 + response, counts,
  response = "response", unit = "unit", family = censored_poisson()
)
duration <- data.frame(
  unit = seq_len(n),
  a = qlnorm(u, 0.3, 0.58),
  b = qlnorm(rev(u), 1.1, 0.58)
)
duration_fit <- gllvmTMB(
  responses(a, b) ~ 1, duration, unit = "unit", family = lognormal()
)
duration_mean <- predict(duration_fit, type = "response")$est

stacked <- stack(duration[c("a", "b")])
long_duration <- data.frame(unit = rep(duration$unit, 2L),
                            response = stacked$ind, value = stacked$values)
duration_long <- gllvmTMB(
  value ~ 0 + response, long_duration,
  response = "response", unit = "unit", family = lognormal()
)
```

```julia
using GLLVModels, Distributions
n = 100
u = (collect(1:n) .- 0.5) ./ n
true_count = vcat(quantile.(Poisson(3), u), quantile.(Poisson(5.4), reverse(u)))
limit = repeat([4, 6]; inner = n)
counts = (
    unit = repeat(1:n; outer = 2),
    response = repeat(["a", "b"]; inner = n),
    value = min.(true_count, limit),
    flag = true_count .>= limit,
)
count_fit = gllvm(
    :(cbind(value, flag) ~ 1), counts;
    response = :response, unit = :unit, family = censored_poisson(),
)
duration = (
    unit = 1:n,
    a = quantile.(LogNormal(0.3, 0.58), u),
    b = quantile.(LogNormal(1.1, 0.58), reverse(u)),
)
duration_fit = gllvm(
    :(responses(a, b) ~ 1), duration; unit = :unit, family = lognormal(),
)
Y = permutedims(hcat(duration.a, duration.b))
duration_mean = predict(duration_fit, Y; type = :response)

long_duration = (
    unit = repeat(duration.unit, 2),
    response = repeat(["a", "b"]; inner = n),
    value = vcat(duration.a, duration.b),
)
duration_long = gllvm(@formula(value ~ 1), long_duration;
                      K = 0, response = :response, unit = :unit, family = lognormal())
```

Both duration predictions report the expected duration on the original
scale. It includes the lognormal mean correction. The censored fit uses
the right-tail probability for observations recorded at a limit.

### Fit ordinal probit and report cutpoints

Both calls fit separate response intercepts and ordinal cutpoints. The
first cutpoint anchors each response at zero. An ordinal response with
two categories has no free cutpoints.

```r
library(gllvmTMB)
ordinal_data <- data.frame(
  unit = rep(1:200, times = 3),
  response = rep(c("a", "b", "c"), each = 200),
  value = c(rep(1:2, c(110, 90)),
            rep(1:3, c(40, 65, 95)),
            rep(1:4, c(24, 41, 81, 54)))
)
fit <- gllvmTMB(
  value ~ 0 + response, ordinal_data,
  response = "response", unit = "unit",
  family = ordinal_probit()
)
cutpoints <- extract_cutpoints(fit)
print(cutpoints)
residual_check <- check_auto_residual(fit)
stopifnot(identical(residual_check, list(status = "ok", messages = character())))
```

```julia
using GLLVModels
Y = permutedims(hcat(
    vcat(fill(1, 110), fill(2, 90)),
    vcat(fill(1, 40), fill(2, 65), fill(3, 95)),
    vcat(fill(1, 24), fill(2, 41), fill(3, 81), fill(4, 54)),
))
responses_in_order = ["a", "b", "c"]
ordinal_data = (
    unit = repeat(1:200; inner = 3),
    response = repeat(responses_in_order, 200),
    value = vec(Y),
)
fit = gllvm(
    @formula(value ~ 1), ordinal_data;
    response = :response, unit = :unit, K = 0,
    family = ordinal_probit(),
)
cutpoints = extract_cutpoints(
    fit, Y; response_names = responses_in_order,
)
println(cutpoints)
residual_check = check_auto_residual(fit; rule = :gllvmtmb)
@assert residual_check == (status = "ok", messages = String[])
```

For the same model in wide data, put each response in its own column.
The formula still fits a separate intercept and separate cutpoints for
each response, without a latent term.

```r
ordinal_wide <- reshape(
  ordinal_data, idvar = "unit", timevar = "response", direction = "wide"
)
names(ordinal_wide) <- sub("^value[.]", "", names(ordinal_wide))
fit_wide <- gllvmTMB(
  responses(a, b, c) ~ 1, ordinal_wide, unit = "unit",
  family = ordinal_probit()
)
print(extract_cutpoints(fit_wide))
```

```julia
ordinal_wide = (; unit = 1:200, a = Y[1, :], b = Y[2, :], c = Y[3, :])
fit_wide = gllvm(
    :(responses(a, b, c) ~ 1), ordinal_wide;
    unit = :unit, family = ordinal_probit(),
)
println(extract_cutpoints(fit_wide, Y; response_names = responses_in_order))
```

Use `ordinal_logit()` in either layout to fit the cumulative-logit
model. The Julia wide columns take one-based category codes. Pass the
same response matrix in fitted column order to obtain cutpoint standard
errors.

Each table contains three free cutpoints. The Julia table uses
`response` as the label column. Use `format = :r` if a downstream
reader needs R's `trait` column. The one-argument Julia call
`extract_cutpoints(fit)` still returns the native cutpoint matrix and
category counts. For a point-estimate table, use
`extract_cutpoints(fit; format = :table, quiet = true)`. Pass the
fitted `Y` when you need standard errors. The same explicit R format
returns a typed empty cutpoint table on the checked unweighted,
unpenalized Gaussian and ordinary Poisson fits. No cutpoint standard
errors are calculated for those fits. For a fitted per-response
ordinal quadrature model, `extract_cutpoints(fit; format = :r)`
returns its point estimates. In the checked five-node probit model,
all five free cutpoints agreed across R and Julia. Check the fit
verdict before interpreting them.

Both residual checks return quietly with status `"ok"`. The R rule
treats ordinal probit and logit as coherent with automatic link-residual
variance, which includes the ordinal liability variance once. The
one-argument Julia diagnostic retains its existing probit advisory.
For an integrated-source fit with different families within a response,
the R rule identifies the affected responses and refuses the check.

### [Fit a latent ordinal model from either layout](@id ordinal-laplace-layouts)

Download the [simulated ordinal responses](assets/ordinal-latent-measurements.csv).
The responses `c`, `a`, and `b` share one unit-level latent axis.
Each response has its own intercept and cutpoints. Both formulas fit
the loadings-only model with Laplace integration.

```r
library(gllvmTMB)
wide <- read.csv("ordinal-latent-measurements.csv")
labels <- c("c", "a", "b")
long <- data.frame(
  unit = rep(wide$unit, length(labels)),
  response = factor(rep(labels, each = nrow(wide)), levels = labels),
  value = unlist(wide[labels], use.names = FALSE)
)
wide_fit <- gllvmTMB(
  responses(c, a, b) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  wide, unit = "unit", family = ordinal_probit()
)
long_fit <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
  long, response = "response", unit = "unit", family = ordinal_probit()
)
c(wide = as.numeric(logLik(wide_fit)), long = as.numeric(logLik(long_fit)))
```

```julia
using GLLVModels, DelimitedFiles
raw, header = readdlm("ordinal-latent-measurements.csv", ',', Int; header = true)
wide = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(raw))))
labels = ["c", "a", "b"]
Y_wide = permutedims(hcat(wide.c, wide.a, wide.b))
long = (
    unit = repeat(wide.unit; inner = 3),
    response = repeat(labels, length(wide.unit)),
    value = vec(Y_wide),
)
wide_fit = gllvm(
    :(responses(c, a, b) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    wide; unit = :unit, family = ordinal_probit(),
)
long_fit = gllvm(
    @formula(value ~ 1), long; response = :response, unit = :unit,
    family = ordinal_probit(), K = 1,
)
(; wide = loglikelihood(wide_fit), long = loglikelihood(long_fit))
```

Julia's wide fit follows formula column order. The long fit sorts
response labels. For Wald cutpoints, pass the fitted response matrix
in each model's order. Compare loading covariance after aligning the
labels, since loading signs can change across fits.

Use `ordinal_logit()` for the cumulative-logit model. For a separate
variational probit analysis, use the
[wide variational formula](@ref fit-ordinal-probit-variational).


### [Fit count and detection data together](@id fit-integrated-sources)

Download the [integrated-source example data](assets/structured-rank-isdm.csv).
The 180 synthetic rows pair two responses and 30 units with two count
sources and one detection survey. `value` is the measured count or
detection, and `response` and `unit` identify the measurement. Each
count source has its own observation formula using `obs`. The known
log support enters the main formula as an offset.

```r
library(gllvmTMB)

data <- read.csv("structured-rank-isdm.csv")
sources <- isdm_sources(
  literature = isdm_source(poisson(), ~ 1 + obs),
  survey = binomial("cloglog"),
  gbif = isdm_source(poisson(), ~ 1 + obs)
)
formula <- value ~ 0 + response + response:env + offset(log_support) +
  latent(0 + response | unit, d = 1, unique = FALSE)
fit <- gllvmTMB(
  formula, data, family = sources, response = "response", unit = "unit",
  control = gllvmTMBcontrol(se = FALSE)
)
rows <- data[c(128, 12, 80, 107, 17, 141), ]
conditional <- predict(fit, newdata = rows, type = "link")$est
fixed_only <- predict(fit, newdata = rows, type = "link", re_form = ~0)$est
data.frame(row = rows$row, conditional, fixed_only)
```

```julia
using DelimitedFiles, Distributions, GLLVModels

values, header = readdlm("structured-rank-isdm.csv", ',', Any; header = true)
data = NamedTuple{Tuple(Symbol.(vec(header)))}(
    (String.(values[:, 1]), String.(values[:, 2]), Float64.(values[:, 3]),
     String.(values[:, 4]), Float64.(values[:, 5]), Float64.(values[:, 6]),
     Float64.(values[:, 7]), Int.(values[:, 8])),
)
sources = isdm_sources(
    literature = isdm_source(Poisson(); observation = :(~ 1 + obs)),
    survey = (Binomial(), CLogLogLink()),
    gbif = isdm_source(Poisson(); observation = :(~ 1 + obs)),
)
formula = :(value ~ 0 + response + response & env + offset(log_support) +
            latent(0 + response | unit, d = 1, unique = false))
fit = gllvm(
    formula, data; family = sources, response = :response, unit = :unit,
)
rows = map(column -> column[[128, 12, 80, 107, 17, 141]], data)
conditional = predict(fit; newdata = rows, type = :link).est
fixed_only = predict(fit; newdata = rows, type = :link, re_form = :zero).est
(; rows.row, conditional, fixed_only)
```

Both fits estimate relative intensity. The default prediction includes
the fitted effect for a known unit. Use `re_form = ~0` in R or
`re_form = :zero` in Julia for fixed effects plus the offset. A new
unit has no fitted effect, so it gets the same fixed-only prediction.
Use `type = "response"` in R or `type = :response` in Julia for expected
counts at the supplied support and detection probabilities. Compare
fixed coefficients by name. Julia keeps the source declaration order. The fitted R report orders the source columns differently on this example.

For an existing Julia formula call, use `gllvm(formula, data; family,
response = :trait, unit = :cell_id)` when those are your column names.
The specialized `fit_isdm_gllvm(formula, data; family)` retains its
original column defaults.

### [Read training prediction standard errors](@id integrated-source-prediction-se)

Fit with standard errors enabled before asking for uncertainty. The
following calls reuse the data, sources and formula above.

```r
fit_se <- gllvmTMB(
  formula, data, family = sources, response = "response", unit = "unit",
  control = gllvmTMBcontrol(se = TRUE)
)
link_se <- predict(fit_se, type = "link", se.fit = TRUE)$se.fit
response_se <- predict(fit_se, type = "response", se.fit = TRUE)$se.fit
fixed_covariance <- vcov(fit_se)
data.frame(row = data$row, link_se, response_se)
```

```julia
fit_se = gllvm(
    formula, data; family = sources, response = :response, unit = :unit, se = true,
)
link_se = predict(fit_se; type = :link, se_fit = true).se_fit
response_se = predict(fit_se; type = :response, se_fit = true).se_fit
fixed_covariance = vcov(fit_se)
(; data.row, link_se, response_se)
```

These standard errors propagate uncertainty in the fixed coefficients
while holding the fitted unit effects fixed. Link-scale standard errors
are the same with or without fitted unit effects. On the response scale,
the derivative uses the requested prediction, so conditional and
fixed-only standard errors can differ. Use `vcov(fit_se; corr = true)`
in Julia or `vcov(fit_se, corr = TRUE)` in R for fixed-effect correlations.
Both engines currently provide prediction standard errors only for the
training rows.

### [Check integrated-source residuals](@id integrated-source-rq-diagnostics)

Use the fitted count and detection model from the example above. Each
retained observation gets a residual from the CDF for its own family,
evaluated at the fitted conditional predictor.

```r
rq <- residuals(fit, scale = "uniform", seed = 1924)
one_response <- residuals(fit, scale = "uniform", seed = 1924, trait = "sp2")
qq <- predictive_check(fit, type = "rq_qq", seed = 1924)
head(diagnostic_table(qq))
qq
```

```julia
rq = diagnostic_table(residuals(fit; scale = :uniform, seed = 1924))
one_response = diagnostic_table(
    residuals(fit; scale = :uniform, seed = 1924, response = "sp2"),
)
qq = predictive_check(fit; type = :rq_qq, seed = 1924)
diagnostic_table(qq)
qq
```

`cdf_lower` and `cdf_upper` bound each uniform draw. Use the default
normal scale to read the corresponding normal quantile. Selecting one
response before drawing uses the seed on the selected rows, so the
draws can differ from a later subset of `rq`. The Q–Q plot separates
the Poisson counts and binomial detections within each response.

### [Simulate and rank integrated-source responses](@id simulate-integrated-sources)

Use the same fitted model to draw new count and detection responses.
Each column holds one draw, in the order of the retained measurement
rows. Set `condition_on_RE` to hold the fitted unit effects fixed. Leave
it at its simulation default to redraw the unit scores and unique
effects. On fresh data, both packages reuse fitted effects for known
units and predict with zero unit effect for unseen units.

```r
sims <- simulate(fit, nsim = 50L, seed = 1924, condition_on_RE = TRUE)
rank <- residuals(
  fit, type = "simulation_rank", scale = "uniform",
  nsim = 50L, seed = 1924, condition_on_RE = TRUE
)
qq_rank <- predictive_check(
  fit, type = "rq_qq", residual_type = "simulation_rank",
  nsim = 50L, seed = 1924, condition_on_RE = TRUE
)
qq_rank
```

```julia
sims = simulate(fit; nsim = 50, seed = 1924, condition_on_RE = true)
rank = diagnostic_table(residuals(
    fit; type = :simulation_rank, scale = :uniform,
    nsim = 50, seed = 1924, condition_on_RE = true,
))
qq_rank = predictive_check(
    fit; type = :rq_qq, residual_type = :simulation_rank,
    nsim = 50, seed = 1924, condition_on_RE = true,
)
qq_rank
```

Simulation ranks compare a measurement with all draws for its fitted
row and randomize any ties. With a seed, tie randomization uses a
separate stream initialized at `seed + 1`. Selecting a response leaves
the simulation stream intact and uses the tie-breaking stream on the
selected rows. Exact same-seed marginal draws require the same fitted
loading orientation and unit order. Equivalent loading signs give the
same model covariance and can give different individual draws.

### [Check simulated integrated-source responses](@id check-simulated-integrated-sources)

Use a rootogram for the Poisson count rows. Here, counts above four
share a tail bin. A grouped check includes counts and detections and
compares the observed statistic with the simulated median and central
95% interval. A density overlay pools the simulations within each
response and is most useful as a descriptive view for continuous data.

```r
bins <- predictive_check(fit, type = "rootogram", nsim = 13L, seed = 1924,
                         max_count = 4L)
groups <- predictive_check(fit, type = "stat_grouped", group = "family",
                           stat = "zero_fraction", nsim = 13L, seed = 1924)
densities <- predictive_check(fit, type = "dens_overlay", nsim = 13L, seed = 1924)

diagnostic_table(bins)
groups
densities
```

```julia
bins = predictive_check(fit; type = :rootogram, nsim = 13, seed = 1924,
                        max_count = 4)
groups = predictive_check(fit; type = :stat_grouped, group = :family,
                          stat = :zero_fraction, nsim = 13, seed = 1924)
densities = predictive_check(fit; type = :dens_overlay, nsim = 13, seed = 1924)

diagnostic_table(bins)
groups
densities
```

Both packages condition on the fitted unit effects here. Pass
`condition_on_RE = FALSE` in R or `condition_on_RE = false` in Julia to
redraw them. With no group specified, the grouped check reports one row
per response. Use `diagnostic_table` to read the grouped values or the
observed and simulated rows behind the density curves.

### Variance shares and covariance

With one row per unit and `latent(..., unique = true)`, both packages fix a
small Gaussian observation residual SD and estimate the rest of the
diagonal variance per response. `GLLVModels.VP(fit)` gives the shares
`rr_B`, `diag_B` and `residual`, with one named row per response.

`extract_Sigma(fit)` gives the unit covariance and correlation. Use
`part = :shared` for the loading covariance or `part = :unique` for the
response-specific diagonal. The covariance at this tier excludes the fixed
observation residual.

For a plain single-tier `GllvmFit` with `has_diag = true`,
`GLLVModels.VP(fit)` gives the shared and combined diagonal shares.
Estimating separate observation-level and unit-level shares requires
replicated observations.

### Keep an existing call or adopt the shared names

| Data layout | Preferred spelling | Existing spelling that still works |
| --- | --- | --- |
| Wide table, R and Julia | `responses(...)` | `traits(...)` |
| Long table, R | `response` and `unit` | `trait` and `unit` |
| Long table, Julia | `response` and `unit` | `species` and `site` |

Keep your current column names if they already describe your data. For
example, `response = :species, unit = :site` selects columns named `species`
and `site` in Julia. Omitted selectors keep their existing defaults.
For the quoted wide Gaussian formula, keep `unique = false` and use
`method = :profile, format = :matrix` when you want the paired R interval.

### [Compare named COM-Poisson ranks](@id compare-compoisson-ranks)

Use [the two-response count example](assets/structured-rank-compoisson-blocked.csv) to
compare blocked rank selection. The 36 rows come from 12 units. Each
whole unit belongs to one fold, and two missing counts remain in the
input. The fit estimates a log-rate intercept per response and one
shared COM-Poisson dispersion exponent. Rank zero keeps a separate
diagonal variance per response for each named kernel.

```r
library(gllvmTMB)
data <- read.csv("structured-rank-compoisson-blocked.csv")
units <- unique(data$unit)
group <- match(data$unit, units)
folds <- 1L + (group - 1L) %% 2L
K <- 0.45^abs(outer(seq_along(units), seq_along(units), "-"))
I12 <- diag(length(units))
dimnames(K) <- dimnames(I12) <- list(units, units)

fit_counts <- function(table, fold_ids) gllvmTMB(
  responses(count_a, count_b) ~ 1 +
    kernel_latent(unit, K = K, unique = TRUE, name = "phy") +
    kernel_latent(unit, K = I12, unique = TRUE, name = "tip"),
  table, unit = "unit", family = COMPoisson(),
  rank_candidates = list(phy = 0L, tip = 0L),
  rank_criterion = "blocked_cv", rank_folds = fold_ids
)
fit <- fit_counts(data, folds)
coef(fit)
nobs(fit)
logLik(fit)
```

```julia
using DelimitedFiles, GLLVModels, LinearAlgebra

raw, _ = readdlm("structured-rank-compoisson-blocked.csv", ',', Any; header = true)
data = (; unit = strip.(String.(raw[:, 1]), '"'), count_a = Int.(raw[:, 2]),
        count_b = [value == "NA" ? missing : Int(value) for value in raw[:, 3]])
units = unique(data.unit)
group = Dict(unit => i for (i, unit) in enumerate(units))
folds = [1 + mod(group[unit] - 1, 2) for unit in data.unit]
n = length(units)
K = [0.45^abs(i - j) for i in 1:n, j in 1:n]
I12 = Matrix{Float64}(I, n, n)

fit_counts(table, fold_ids) = gllvm(
    :(responses(count_a, count_b) ~ 1 +
        kernel_latent(unit, K = K, unique = true, name = "phy") +
        kernel_latent(unit, K = I12, unique = true, name = "tip")),
    table; unit = :unit, family = COMPoisson(), kernel_env = (; K, I12),
    rank_candidates = (; phy = 0, tip = 0),
    rank_criterion = :blocked_cv, rank_folds = fold_ids,
)
fit = fit_counts(data, folds)
coef(fit)
nobs(fit)
loglikelihood(fit)
```

Both packages take a wide formula for this rank selector. If your data
are long, keep a measurement ID that distinguishes repeated rows in
the same unit. Store one row per measurement and response, including
missing counts, and assign the fold using the unit.

```r
long <- rbind(
  data.frame(measurement = seq_len(nrow(data)), unit = data$unit,
             response = "count_a", value = data$count_a),
  data.frame(measurement = seq_len(nrow(data)), unit = data$unit,
             response = "count_b", value = data$count_b)
)
long <- long[rev(seq_len(nrow(long))), ]
stopifnot(!anyDuplicated(long[c("measurement", "response")]))
wide <- reshape(long, idvar = c("measurement", "unit"),
                timevar = "response", direction = "wide")
wide <- wide[order(wide$measurement), ]
stopifnot(!anyDuplicated(wide$measurement))
wide <- data.frame(unit = wide$unit, count_a = wide$value.count_a,
                   count_b = wide$value.count_b)
wide_folds <- 1L + (match(wide$unit, units) - 1L) %% 2L
fit_from_long <- fit_counts(wide, wide_folds)
```

```julia
measurement = collect(eachindex(data.unit))
long = (; measurement = vcat(measurement, measurement),
         unit = vcat(data.unit, data.unit),
         response = repeat(["count_a", "count_b"]; inner = length(measurement)),
         value = vcat(data.count_a, data.count_b))
long = map(reverse, long)
counts = Dict(zip(zip(long.measurement, long.response), long.value))
@assert length(counts) == length(long.value)
unit_by_measurement = Dict(zip(long.measurement, long.unit))
@assert all(unit_by_measurement[id] == unit for (id, unit) in zip(long.measurement, long.unit))
ids = sort(unique(long.measurement))
wide = (; unit = [unit_by_measurement[id] for id in ids],
         count_a = [counts[(id, "count_a")] for id in ids],
         count_b = [counts[(id, "count_b")] for id in ids])
wide_folds = [1 + mod(group[unit] - 1, 2) for unit in wide.unit]
fit_from_long = fit_counts(wide, wide_folds)
```

Julia resolves kernel matrices from `kernel_env`. Use `kernel_labels`
to specify the matrix order explicitly. Pass one shared label vector or
a named tuple of label vectors keyed by kernel name. Use
`select_lv(formula, data; family, ranks, criterion, folds, ...)` to
inspect candidate and fold results directly. For a fitted Julia model,
`fit.select_lv.attempts` retains those results. In both packages the
refit likelihood is available, and AIC and BIC have no value on this
route. Inspect each fold's message with `select_lv` when selection is
incomplete. In the checked unreplicated example, one R fold estimated
log-rate intercepts above 50. Evaluating the same parameters in Julia
reproduced the training likelihood and held-out score. Julia's
optimizer still left that fold incomplete and returned no selected fit.

### [Compare hurdle ranks on repeated units](@id compare-hurdle-ranks)

Use the [two-response count table](assets/structured-rank-hurdle-poisson-formula.csv).
Each unit has five rows and belongs to one fold. A measured zero
contributes to the occurrence fit. A positive count contributes to
occurrence and to its zero-truncated Poisson model. Both fits exclude
the two missing measurements.

```r
library(gllvmTMB)
data <- read.csv("structured-rank-hurdle-poisson-formula.csv")
units <- sort(unique(data$unit))
K <- 0.6^abs(outer(seq_along(units), seq_along(units), "-"))
dimnames(K) <- list(units, units)

fit_counts <- function(table) gllvmTMB(
  responses(a, b) ~ 1 +
    phylo_latent(0 + trait | unit, vcv = K, unique = TRUE) +
    latent(0 + trait | unit, unique = TRUE),
  table, unit = "unit", cluster = "unit", family = hurdle_poisson(),
  rank_candidates = list(phy = 0L, tip = 0L),
  rank_criterion = "blocked_cv", rank_folds = table$fold
)
fit <- fit_counts(data)
nobs(fit)
logLik(fit)
family(fit)
print(fit)
fit$select_lv$folds
```

```julia
using GLLVModels, DelimitedFiles
raw, _ = readdlm("structured-rank-hurdle-poisson-formula.csv", ','; header=true)
count_column(j) = [x == "NA" ? missing : Float64(x) for x in raw[:, j]]
data = (unit = String.(raw[:, 1]), a = count_column(2), b = count_column(3), fold = Int.(raw[:, 4]))
units = sort(unique(data.unit))
K = [0.6^abs(i-j) for i in eachindex(units), j in eachindex(units)]

fit_counts(table) = gllvm(
    :(responses(a, b) ~ 1 +
      phylo_latent(0 + response | unit, vcv = K, unique = true) +
      latent(0 + response | unit, unique = true)),
    table; unit = :unit, cluster = :unit, family = hurdle_poisson(),
    kernel_env = (; K), rank_candidates = (; phy = 0, tip = 0),
    rank_criterion = :blocked_cv, rank_folds = table.fold,
)
fit = fit_counts(data)
nobs(fit)
loglikelihood(fit)
family(fit)
print(fit)
only(fit.select_lv.attempts).folds
```

Both selectors take a wide formula. If the counts arrive in a long table,
keep the original measurement ID and the fold label when reshaping.
Repeated measurements within a unit share the fold, and zeros remain
observed counts.

```r
long <- rbind(
  data.frame(measurement = seq_len(nrow(data)), unit = data$unit,
             fold = data$fold, response = "a", value = data$a),
  data.frame(measurement = seq_len(nrow(data)), unit = data$unit,
             fold = data$fold, response = "b", value = data$b)
)
long <- long[rev(seq_len(nrow(long))), ]
stopifnot(!anyDuplicated(long[c("measurement", "response")]))
wide <- reshape(long, idvar = c("measurement", "unit", "fold"),
                timevar = "response", direction = "wide")
wide <- wide[order(wide$measurement), ]
stopifnot(!anyDuplicated(wide$measurement))
wide <- data.frame(unit = wide$unit, a = wide$value.a, b = wide$value.b, fold = wide$fold)
fit_from_long <- fit_counts(wide)
```

```julia
measurement = collect(eachindex(data.unit))
long = (; measurement = vcat(measurement, measurement),
         unit = vcat(data.unit, data.unit), fold = vcat(data.fold, data.fold),
         response = repeat(["a", "b"]; inner = length(measurement)),
         value = vcat(data.a, data.b))
long = map(reverse, long)
counts = Dict(zip(zip(long.measurement, long.response), long.value))
metadata = Dict(zip(long.measurement, zip(long.unit, long.fold)))
@assert length(counts) == length(long.value)
@assert all(metadata[id] == (unit, fold) for (id, unit, fold) in
            zip(long.measurement, long.unit, long.fold))
ids = sort(unique(long.measurement))
wide = (; unit = [metadata[id][1] for id in ids],
         a = [counts[(id, "a")] for id in ids], b = [counts[(id, "b")] for id in ids],
         fold = [metadata[id][2] for id in ids])
fit_from_long = fit_counts(wide)
```

R lists zero and missing counts directly in the fold table. Julia
lists the measured and positive counts. Subtract positives from
measured counts to get zeros. Subtract measured counts from all
response positions in that fold to get the missing count.

Use `cluster` to point to the same grouping column as `unit`. The
pinned R source terms use `trait` in the formula bars. Julia uses
`response` and accepts the legacy spelling. Julia looks up `vcv = K` in `kernel_env` and uses sorted unit labels by
default. Use `kernel_labels` if the matrix uses a different order.
Both fits add the same small diagonal ridge to the supplied phylogenetic
covariance. The ordinary unit source uses an identity matrix.

The fitted family report lists the occurrence link before the positive
response link. The display counts a unit when it contains a measured
response, including a measured zero. Its positive count includes only
measurements used by the positive-response model.

The checked models also include rank-zero cell-BIC fits with
`hurdle_nbinom2()` in both packages and `delta_beta()` in R paired
with `BetaHurdle()` in Julia. In Julia, call `select_lv` directly
with `ranks`, `criterion` and `folds` to inspect incomplete candidates.

### [Simulate a balanced Gaussian design](@id simulate-balanced-gaussian)

Generate three measurements per unit for three responses. Both calls
use the same between-unit loadings, within-unit variance and a separate
observation variance for each response. The simulator's original
`trait` column supplies the `response` label used in the long table.

```r
sim <- gllvmTMB::simulate_unit_trait(
  n_units = 12L, n_obs_per_unit = 3L, n_traits = 3L,
  alpha = c(-1, 0.5, 2), Lambda_B = matrix(c(0.7, -0.3, 0.4), ncol = 1L),
  psi_W = 0.25, sigma2_eps = c(0, 0.3, 0.75), seed = 917L
)
data <- transform(sim$data, response = trait)
data <- data[c("unit", "observation", "response", "value", "unit_observation")]
head(data)
```

```julia
using GLLVModels

sim = simulate_unit_trait(;
    n_units = 12, n_obs_per_unit = 3, n_traits = 3,
    alpha = [-1.0, 0.5, 2.0], Lambda_B = reshape([0.7, -0.3, 0.4], :, 1),
    psi_W = 0.25, sigma2_eps = [0.0, 0.3, 0.75], r_compat = true, seed = 917,
)
data = (; sim.data.unit, sim.data.observation, response = sim.data.trait,
        sim.data.value, sim.data.unit_observation)
map(column -> column[1:6], data)
```

The Julia default still returns a response matrix. Use a Julia RNG
with `simulate_unit_trait(rng; ...)` for a reproducible native run.
The explicit R seed follows R's draw order, including skipping a draw
when its standard deviation is zero.

### [Predict missing Gaussian response cells](@id predict-missing-gaussian-response-cells)

Use `predict_missing(fit)` to get predictions for unmeasured responses.
Both layouts below fit the same two response means. The unit identifier
can appear twice in the wide report when both its responses are missing.

```r
library(gllvmTMB)

wide <- data.frame(unit = 1:24, a = 1 + sin(1:24), b = 2 + cos(1:24))
wide$a[c(2, 23)] <- NA
wide$b[c(3, 23)] <- NA
long <- rbind(
  data.frame(unit = wide$unit, response = "a", value = wide$a),
  data.frame(unit = wide$unit, response = "b", value = wide$b)
)
policy <- miss_control(response = "include")
wide_fit <- gllvmTMB(responses(a, b) ~ 1, wide, unit = "unit", missing = policy)
long_fit <- gllvmTMB(value ~ 0 + response, long, unit = "unit",
                     response = "response", missing = policy)

wide_predictions <- predict_missing(wide_fit, se = TRUE)
long_predictions <- predict_missing(long_fit, se = TRUE)
```

```julia
using GLLVModels

unit = collect(1:24)
a = Union{Missing,Float64}[1 + sin(i) for i in unit]
b = Union{Missing,Float64}[2 + cos(i) for i in unit]
a[[2, 23]] .= missing
b[[3, 23]] .= missing
wide = (; unit, a, b)
long = (; unit = vcat(unit, unit), response = repeat(["a", "b"]; inner = 24),
          value = vcat(a, b))
policy = miss_control(response = "include")
wide_fit = gllvm(:(responses(a, b) ~ 1), wide; unit = :unit, missing = policy)
long_fit = gllvm(@formula(value ~ 1), long; K = 0, unit = :unit,
                 response = :response, keep_data = true, missing = policy)

wide_predictions = predict_missing(wide_fit; se = true)
long_predictions = predict_missing(long_fit; se = true)
```

The wide report's `original_row` indexes the input table and `model_row`
indexes its stacked response cells. For the long table, both index the
original long rows. Match the two reports by unit and response to compare
their estimates. For wide input, R calls the response column `trait`.
Julia uses `response` by default and offers `format = :r_table` for R's label.

Both fits count 44 measured responses. Use `response = "drop"` inside
`miss_control()` to get an empty missing-response report.
In these rank-zero Gaussian fits, both packages default to the link
scale, and `se = true` gives the standard error of the fitted mean and
the larger standard error for a new observation. Julia supports
`se_route = :quad` on this rank-zero route.

#### Propagate uncertainty from latent scores

For a Gaussian ML fit with latent scores, the default `"quad"` adds the
separate score variances to the fixed-effect variance. Use `"joint"`
to include the covariances between those terms. Use `"joint_load"`
to also propagate the loadings directly. All three report the same
point prediction and add observation variance to the mean variance
for a new observation.

The simulation route draws fixed effects, latent scores and loadings
together. It recomputes the prediction in each draw and reports empirical
90% and 95% quantiles for the fitted mean and a new observation.
Use the same explicit seed when comparing independently fitted R and
Julia models. The R example uses a tighter optimizer tolerance so
the fitted parameters agree closely before comparing the draws.

For parametric bootstrap, `se_route = "boot"` simulates complete data
and refits the original ML estimator with the same mask. `boot_dgp = "reml"`
uses an auxiliary restricted fit to generate the data. The original
ML prediction still anchors the intervals. Read `n_boot_ok` alongside
the intervals. If fewer than half the refits succeed, the report
withholds both standard errors and all limits.

Download the [Gaussian response table](assets/structured-rank-gaussian.csv).
Mask two cells and fit one latent factor in either input layout.

```r
library(gllvmTMB)

wide <- read.csv("structured-rank-gaussian.csv")
wide$unit <- seq_len(nrow(wide))
wide$t1[2] <- NA
wide$t2[3] <- NA
long <- do.call(rbind, lapply(c("t1", "t2", "t3", "t4"), function(nm) {
  data.frame(unit = wide$unit, response = nm, value = wide[[nm]])
}))
policy <- miss_control(response = "include")
fit_control <- gllvmTMBcontrol(
  optimizer = "optim", optArgs = list(method = "BFGS", control = list(reltol = 1e-13))
)
wide_fit <- gllvmTMB(
  responses(t1, t2, t3, t4) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  wide, unit = "unit", missing = policy, control = fit_control
)
long_fit <- gllvmTMB(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
  long, response = "response", unit = "unit", missing = policy, control = fit_control
)
wide_predictions <- predict_missing(wide_fit, se = TRUE, se_route = "joint_load")
long_predictions <- predict_missing(long_fit, se = TRUE, se_route = "joint_load")
wide_sim <- predict_missing(wide_fit, se = TRUE, se_route = "sim",
                            n_sim = 128L, sim_seed = 7159L)
long_sim <- predict_missing(long_fit, se = TRUE, se_route = "sim",
                            n_sim = 128L, sim_seed = 7159L)
wide_boot <- predict_missing(wide_fit, se = TRUE, se_route = "boot",
                             n_boot = 8L, boot_seed = 818L, boot_dgp = "reml")
long_boot <- predict_missing(long_fit, se = TRUE, se_route = "boot",
                             n_boot = 8L, boot_seed = 818L, boot_dgp = "reml")
```

```julia
using DelimitedFiles, GLLVModels

raw, _ = readdlm("structured-rank-gaussian.csv", ',', Float64; header = true)
unit = collect(axes(raw, 1))
t1, t2, t3, t4 = [Vector{Union{Missing,Float64}}(raw[:, i]) for i in 1:4]
t1[2] = missing
t2[3] = missing
wide = (; unit, t1, t2, t3, t4)
long = (; unit = repeat(unit, 4),
          response = repeat(["t1", "t2", "t3", "t4"]; inner = length(unit)),
          value = vcat(t1, t2, t3, t4))
policy = miss_control(response = "include")
wide_fit = gllvm(
    :(responses(t1, t2, t3, t4) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    wide; unit = :unit, missing = policy,
)
long_fit = gllvm(@formula(value ~ 1), long; K = 1, response = :response,
                 unit = :unit, keep_data = true, missing = policy)
wide_predictions = predict_missing(wide_fit; se = true, se_route = :joint_load)
long_predictions = predict_missing(long_fit; se = true, se_route = :joint_load)
wide_sim = predict_missing(wide_fit; se = true, se_route = :sim, n_sim = 128, sim_seed = 7159)
long_sim = predict_missing(long_fit; se = true, se_route = :sim, n_sim = 128, sim_seed = 7159)
wide_boot = predict_missing(wide_fit; se = true, se_route = :boot,
                            n_boot = 8, boot_seed = 818, boot_dgp = :reml)
long_boot = predict_missing(long_fit; se = true, se_route = :boot,
                            n_boot = 8, boot_seed = 818, boot_dgp = :reml)
```

### Predict missing Poisson counts

Download the [Poisson response table](assets/structured-rank-poisson.csv).
Here each response has its own intercept. In Julia's long formula,
`value ~ 1` fits those separate intercepts after reshaping by `response`
and `unit`. The R long formula spells them out as `0 + response`.

The include policy keeps the unmeasured cells in the report without
counting them in the likelihood. Observed zero counts still contribute.
Use `type = "response"` in R or `type = :response` in Julia to report
expected counts. The default reports the log mean. These Poisson fits
provide point predictions for missing cells.

```r
library(gllvmTMB)

wide <- read.csv("structured-rank-poisson.csv")[c("t1", "t2", "t3")]
wide$unit <- seq_len(nrow(wide))
wide$t1[2] <- NA_integer_
wide$t2[3] <- NA_integer_
long <- do.call(rbind, lapply(c("t1", "t2", "t3"), function(nm) {
  data.frame(unit = wide$unit, response = nm, value = wide[[nm]])
}))
policy <- miss_control(response = "include")
fit_control <- gllvmTMBcontrol(
  optimizer = "optim", optArgs = list(method = "BFGS", control = list(reltol = 1e-13))
)
wide_fit <- gllvmTMB(responses(t1, t2, t3) ~ 1, wide, unit = "unit",
                     family = poisson(), missing = policy, control = fit_control)
long_fit <- gllvmTMB(value ~ 0 + response, long, response = "response",
                     unit = "unit", family = poisson(), missing = policy, control = fit_control)
wide_counts <- predict_missing(wide_fit, type = "response")
long_counts <- predict_missing(long_fit, type = "response")
```

```julia
using DelimitedFiles, GLLVModels
using Distributions: Poisson

raw, _ = readdlm("structured-rank-poisson.csv", ',', Int; header = true)
unit = collect(axes(raw, 1))
t1, t2, t3 = [Vector{Union{Missing,Int}}(raw[:, i]) for i in 1:3]
t1[2] = missing
t2[3] = missing
wide = (; unit, t1, t2, t3)
long = (; unit = repeat(unit, 3),
          response = repeat(["t1", "t2", "t3"]; inner = length(unit)),
          value = vcat(t1, t2, t3))
policy = miss_control(response = "include")
wide_fit = gllvm(:(responses(t1, t2, t3) ~ 1), wide; unit = :unit,
                 family = Poisson(), missing = policy)
long_fit = gllvm(@formula(value ~ 1), long; response = :response, unit = :unit,
                 family = Poisson(), K = 0, keep_data = true, missing = policy)
wide_counts = predict_missing(wide_fit; type = :response)
long_counts = predict_missing(long_fit; type = :response)
```

### Predict missing NB2 counts

Download the [NB2 response table](assets/structured-rank-named-nb2.csv).
Use separate intercepts and a separate NB2 size for each response.
The same include policy keeps unmeasured positions available for
prediction. In Julia, `keep_data = true` records the row keys in either
layout. Set `type = :response` or `type = "response"` for expected counts.

```r
library(gllvmTMB)

wide <- read.csv("structured-rank-named-nb2.csv")[c("t1", "t2", "t3")]
wide$unit <- seq_len(nrow(wide))
long <- do.call(rbind, lapply(c("t1", "t2", "t3"), function(nm) {
  data.frame(unit = wide$unit, response = nm, value = wide[[nm]])
}))
policy <- miss_control(response = "include")
fit_control <- gllvmTMBcontrol(
  optimizer = "optim", optArgs = list(method = "BFGS", control = list(reltol = 1e-13))
)
wide_fit <- gllvmTMB(responses(t1, t2, t3) ~ 1, wide, unit = "unit",
                     family = nbinom2(), missing = policy, control = fit_control)
long_fit <- gllvmTMB(value ~ 0 + response, long, response = "response",
                     unit = "unit", family = nbinom2(), missing = policy,
                     control = fit_control)
wide_counts <- predict_missing(wide_fit, type = "response")
long_counts <- predict_missing(long_fit, type = "response")
```

```julia
using DelimitedFiles, GLLVModels

raw, _ = readdlm("structured-rank-named-nb2.csv", ',', Any; header = true)
unit = collect(axes(raw, 1))
t1, t2, t3 = [[x == "NA" ? missing : Int(x) for x in raw[:, j]] for j in 3:5]
wide = (; unit, t1, t2, t3)
long = (; unit = repeat(unit, 3),
          response = repeat(["t1", "t2", "t3"]; inner = length(unit)),
          value = vcat(t1, t2, t3))
policy = miss_control(response = "include")
wide_fit = gllvm(:(responses(t1, t2, t3) ~ 1), wide; unit = :unit,
                 family = nbinom2(), keep_data = true, missing = policy)
long_fit = gllvm(@formula(value ~ 1), long; response = :response, unit = :unit,
                 family = nbinom2(), K = 0, keep_data = true, missing = policy)
wide_counts = predict_missing(wide_fit; type = :response)
long_counts = predict_missing(long_fit; type = :response)
```

For a one-factor fit, add `latent(1 | unit, d = 1, unique = false)`
to either wide formula. In R long data add
`latent(0 + response | unit, d = 1, unique = FALSE)`. In Julia long
data set `K = 1`. These count models report point predictions for missing
responses. Julia also accepts `disp_group = nothing` for a model with
one shared size.

### Predict missing grouped-binomial probabilities

Download the [binomial response table](assets/structured-rank-binomial.csv).
It stores successes. Reconstruct the trial counts as in the rank-selection
example, then withhold one success count and one failure count. Either
missing component excludes the cell from the likelihood. Prediction on the
response scale returns a success probability. The conditional mode still
uses the trial counts at observed cells. Wide pairs with zero total trials
are unmeasured. Long `cbind` formulas require positive trials when both
counts are present.

```r
library(gllvmTMB)

wide <- read.csv("structured-rank-binomial.csv")[c("t1", "t2", "t3")]
wide$unit <- seq_len(nrow(wide))
for (j in 1:3) {
  wide[[paste0("f", j)]] <- 12L + (wide$unit + j) %% 4L - wide[[j]]
}
wide$t1[2] <- NA_integer_
wide$f2[3] <- NA_integer_
long <- do.call(rbind, lapply(1:3, function(j) {
  data.frame(unit = wide$unit, response = paste0("t", j),
             success = wide[[j]], failure = wide[[paste0("f", j)]])
}))
policy <- miss_control(response = "include")
fit_control <- gllvmTMBcontrol(
  optimizer = "optim", optArgs = list(method = "BFGS", control = list(reltol = 1e-13))
)
wide_fit <- gllvmTMB(
  responses(t1 = cbind(t1, f1), t2 = cbind(t2, f2), t3 = cbind(t3, f3)) ~ 1,
  wide, unit = "unit", family = binomial(), missing = policy, control = fit_control
)
long_fit <- gllvmTMB(
  cbind(success, failure) ~ 0 + response, long, response = "response", unit = "unit",
  family = binomial(), missing = policy, control = fit_control
)
wide_prob <- predict_missing(wide_fit, type = "response")
long_prob <- predict_missing(long_fit, type = "response")
```

```julia
using DelimitedFiles, GLLVModels
using Distributions: Binomial

raw, _ = readdlm("structured-rank-binomial.csv", ',', Int; header = true)
unit = collect(axes(raw, 1))
t1, t2, t3 = [Vector{Union{Missing,Int}}(raw[:, j]) for j in 1:3]
f1, f2, f3 = [Vector{Union{Missing,Int}}(12 .+ mod.(unit .+ j, 4) .- raw[:, j]) for j in 1:3]
t1[2] = missing
f2[3] = missing
wide = (; unit, t1, t2, t3, f1, f2, f3)
long = (; unit = repeat(unit, 3),
          response = repeat(["t1", "t2", "t3"]; inner = length(unit)),
          success = vcat(t1, t2, t3), failure = vcat(f1, f2, f3))
policy = miss_control(response = "include")
wide_fit = gllvm(
    :(responses(t1 = cbind(t1, f1), t2 = cbind(t2, f2), t3 = cbind(t3, f3)) ~ 1),
    wide; unit = :unit, family = Binomial(), keep_data = true, missing = policy,
)
long_fit = gllvm(
    :(cbind(success, failure) ~ 1), long; response = :response, unit = :unit,
    family = Binomial(), K = 0, keep_data = true, missing = policy,
)
wide_prob = predict_missing(wide_fit; type = :response)
long_prob = predict_missing(long_fit; type = :response)
```

For single-trial 0/1 responses, give the measured columns directly in
`responses(...)`. Use `value ~ 0 + response` on the R long table and
`@formula(value ~ 1)` on the Julia long table. The expected response is
still a probability.

### Predict missing NB1 counts and Gamma means

Use the two layouts in the NB2 example for either family. Change the
family to `nbinom1()` in both languages for NB1 counts. NB1 fits
response-specific linear overdispersion by default on these calls.

For positive continuous measurements, use `Gamma(link = "log")` in R.
Use `family = Gamma(), disp_group = :response` in both Julia layouts to
match R's separate shape for each response. Julia also supports a shared
Gamma shape when `disp_group` is omitted. On the response scale these
reports give expected counts for NB1 and expected measurements for Gamma.

### Impute a missing Gaussian predictor

Suppose `wide` has one row per unit with columns `unit`, `a`, `b` and
`x`. The matching `long` table has columns `unit`, `response`, `value`
and `x`, with the same predictor value repeated for each response in a
unit. Mark unavailable entries of `x` with `NA` in R or `missing` in
Julia. Both formulas estimate separate response intercepts and a shared
slope for `x`. The Gaussian predictor model `x ~ 1` estimates a mean and
variance across units.

```r
library(gllvmTMB)

policy <- miss_control(predictor = "model")
wide_fit <- gllvmTMB(responses(a, b) ~ 1 + mi(x), wide, unit = "unit",
                    impute = list(x = x ~ 1), missing = policy)
long_fit <- gllvmTMB(value ~ 0 + response + mi(x), long,
                    response = "response", unit = "unit",
                    impute = list(x = x ~ 1), missing = policy)
imputed(long_fit, variable = "x", rows = "missing")
```

```julia
using GLLVModels, StatsModels

policy = miss_control(predictor = "model")
wide_fit = gllvm(:(responses(a, b) ~ 1 + mi(x)), wide; unit = :unit,
                 impute = @formula(x ~ 1), missing = policy)
long_fit = gllvm(:(value ~ 0 + response + mi(x)), long;
                 response = :response, unit = :unit,
                 impute = @formula(x ~ 1), missing = policy)
imputed(long_fit; variable = "x", rows = "missing")
```

Use `rows = "all"` to include measured predictor values. Match the report
to your data by `level_id`. The reported row numbers count fitted units.
With `miss_control(response = "include", predictor = "model")`, a unit
with no measured responses can still contribute its measured predictor
to the likelihood. The default response policy drops such units.

The standard error for a missing predictor combines its conditional
variance with uncertainty in the fitted parameters. The direct Julia
matrix helper `imputed(fit, x; y = Y)` continues to report the conditional
standard deviation with fitted parameters held fixed. Set `se = false`
on the Julia formula fit to skip the calculation, or on `imputed` to
omit standard errors from an existing fit.

### Impute a phylogenetically structured Gaussian predictor

Use long data when the predictor belongs to the response tip. Here
`response` names a tip in `tree`, `unit` names a sampling unit, and
`value` contains the Gaussian measurement. Each tip has one value of
`x`, repeated across units. Repeat `missing` in Julia or `NA` in R
for a tip whose `x` is unknown. Supply a complete response-by-unit grid
and a tree with positive branch lengths and a common root-to-tip height.

```r
fit <- gllvmTMB(
  value ~ 1 + mi(x) + latent(0 + response | unit, d = 1, unique = FALSE),
  data = long, family = gaussian(),
  response = "response", unit = "unit", cluster = "response",
  impute = list(x = x ~ phylo(1 | response, tree = tree)),
  missing = miss_control(predictor = "model")
)
phylo_signal_mi(fit)
imputed(fit)
```

```julia
fit = gllvm(
    :(value ~ 1 + mi(x) + latent(0 + response | unit, d = 1, unique = false)),
    long; response = :response, unit = :unit, cluster = :response,
    impute = (x = :(x ~ phylo(1 | response, tree = tree)),),
    kernel_env = (; tree), missing = miss_control(predictor = "model"),
)
phylo_signal_mi(fit)
imputed(fit)
```

In Julia, bind `tree` to the Newick text or an augmented phylogeny before
fitting. The shared outcome intercept and slope apply across tips. The
latent term models covariance across responses within each unit. The
tree partitions predictor variance between a phylogenetic field and
an independent residual. `phylo_signal_mi(fit)` reports the share assigned
to the field. Julia reports values in tree tip order. Match them to the
input by `level_id`. The standard error includes conditional and
parameter uncertainty. Use
`se = false` on the Julia fit or `control = gllvmTMBcontrol(se = FALSE)`
on the R fit to skip it.

### Impute a missing categorical predictor

Suppose `wide` contains Gaussian responses `t1` and `t2`, one row per
`unit`, and predictor columns `x`, `z` and `w`. The matching `long`
data put the responses in `value` and identify them in `response`.
Each predictor has the same value across the response rows of a unit.
Here `x` has three unordered levels and may be missing. The complete
`z` and `w` columns model the probabilities of those levels. Each
Gaussian response also has its own slope for `z`.

```r
library(gllvmTMB)

policy <- miss_control(predictor = "model")
model <- impute_model(x ~ z + w, family = categorical())
wide_fit <- gllvmTMB(responses(t1, t2) ~ 1 + z + mi(x), wide,
                    unit = "unit", missing = policy, impute = list(x = model))
long_fit <- gllvmTMB(value ~ 0 + response + (0 + response):z + mi(x), long,
                    response = "response", unit = "unit",
                    missing = policy, impute = list(x = model))
imputed(long_fit)
```

```julia
using GLLVModels, StatsModels

policy = miss_control(predictor = "model")
model = impute_model(@formula(x ~ z + w); family = GLLVModels.categorical())
wide_fit = gllvm(:(responses(t1, t2) ~ 1 + z + mi(x)), wide;
                 unit = :unit, missing = policy, impute = model)
long_fit = gllvm(:(value ~ 0 + response + ((0 + response):z) + mi(x)), long;
                 response = :response, unit = :unit,
                 missing = policy, impute = model)
imputed(long_fit)
```

For an ordered `x`, use `family = cumulative_logit()` in the predictor
model in both languages. The order of the levels determines their
one-based scores. For an unordered predictor, `imputed` reports the
most probable level as a one-based code. For an ordered predictor it
reports the expected score, which can fall between levels. Both
reports use `discrete_no_se` for their uncertainty status.

A bare outcome covariate `z` in the wide formula adds one slope per
response. In long data, write `(0 + response):z` for those slopes.
To fit one shared slope, write bare `z` in the long outcome formula.
You can combine a shared `z` slope with separate `w` slopes.

```r
shared_fit <- gllvmTMB(value ~ 0 + response + z + mi(x), long,
                      response = "response", unit = "unit",
                      missing = policy, impute = list(x = model))
mixed_fit <- gllvmTMB(value ~ 0 + response + z + (0 + response):w + mi(x), long,
                     response = "response", unit = "unit",
                     missing = policy, impute = list(x = model))
```

```julia
shared_fit = gllvm(:(value ~ 0 + response + z + mi(x)), long;
                   response = :response, unit = :unit, missing = policy, impute = model)
mixed_fit = gllvm(:(value ~ 0 + response + z + ((0 + response):w) + mi(x)), long;
                  response = :response, unit = :unit, missing = policy, impute = model)
```

Leave a covariate out of the outcome formula if you only want it in
the predictor model.

Use `rows = "all"` to include the measured predictor values. Set
`miss_control(response = "include", predictor = "model")` to retain
units with no measured outcomes. A retained unit can still contribute
a measured predictor to the model.

### Fit one unordered categorical response

Use a long table `diet` with one row per measured category. The example
uses `unit` for the observation ID, `response` for the response label,
`value` for the observed category and `bill` for a predictor. A wide
`responses(...)` companion is unnecessary for this single categorical
measurement column.

```r
library(gllvmTMB)

fit <- gllvmTMB(value ~ 0 + response + (0 + response):bill, diet,
                unit = "unit", response = "response",
                family = multinomial(baseline = "granivore"))
predict(fit, type = "response")
coef(fit)
vcov(fit, corr = TRUE)
```

```julia
using GLLVModels, StatsModels

fit = gllvm(@formula(value ~ 1 + bill), diet;
            unit = :unit, response = :response,
            family = multinomial(baseline = "granivore"))
predict(fit; type = :response)
coef(fit)
vcov(fit; corr = true)
```

Both fits estimate a separate intercept and slope for each contrast
with the baseline. Omit `baseline` to use the first observed level.
Use an R factor or a Julia categorical column to specify a nonalphabetical
level order. Predictions are on the fitted rows. `type = "response"`
returns a row for each category, starting with the baseline.
`type = "link"` returns just the contrasts. The formula fit counts
the contrast rows in `nobs`, so three categories give two contrast
rows per measured observation. The default missing-response policy drops
unmeasured rows. Use `missing = miss_control(response = "include")` to
predict on those retained rows. They contribute no contrast rows to
`nobs(fit)`. The matrix interface using
`GLLVModels.Multinomial()` keeps its existing prediction layout
and defaults.

The coefficient labels identify the category contrast and the predictor.
`coef(fit)` reports the intercepts first, then the contrasts for each
predictor column. `vcov(fit)` uses that same order on both axes. Set
`corr = true` in Julia or `corr = TRUE` in R to see the coefficient
correlations. These are local estimates from the observed information
on the fixed effects. In Julia, `se = false` skips that calculation.
Call `fit = standard_errors(fit)` to recover it at the fitted
coefficients without refitting.

To weight the observations, supply one weight for every expanded contrast
row. Repeat each observation's weight across its contrasts. The example
cycles through full weight, half weight and zero weight.

```r
library(gllvmTMB)

importance <- rep(c(1, 0.5, 0), length.out = nrow(diet))
ncontrast <- length(unique(na.omit(diet$value))) - 1L
fit <- gllvmTMB(value ~ 0 + response + (0 + response):bill, diet,
                unit = "unit", response = "response",
                family = multinomial(baseline = "granivore"),
                weights = rep(importance, each = ncontrast))
predict(fit, type = "response")
```

```julia
using GLLVModels, StatsModels

pattern = (1.0, 0.5, 0.0)
importance = [pattern[mod1(i, 3)] for i in eachindex(diet.value)]
ncontrast = length(unique(skipmissing(diet.value))) - 1
fit = gllvm(@formula(value ~ 1 + bill), diet;
            unit = :unit, response = :response,
            family = multinomial(baseline = "granivore"),
            weights = repeat(importance; inner = ncontrast))
predict(fit; type = :response)
```

The first contrast weight in each observation's block scales its whole
categorical likelihood contribution. Zero removes that contribution.
Both packages still check every measured contrast row to decide whether
to report an ordinary likelihood. For example, a non-unit weight on a
later contrast can disable the likelihood, AIC, BIC, and coefficient
covariance and standard-error reports even when the first weight is one.
Point estimates and category probabilities remain available for the
weighted fit shown here.

Draw replicated categorical responses on the fitted rows with
`simulate(fit)`. The next calls use the weighted fit above.

```r
draws <- simulate(fit, nsim = 3, seed = 90210)
head(draws)
```

```julia
draws = simulate(fit; nsim = 3, seed = 90210)
draws[1:6, :]
```

Each column is one replicate. Rows follow the unit and category order
of `predict(fit; type = :link)` in Julia or
`predict(fit, type = "link")` in R. All zeros in an observation's block
mean a baseline draw. A single one marks a nonbaseline category.
Retained unmeasured outcomes have missing draws across their entire
block. A measured outcome with weight zero still has simulated draws.
Fresh data are unavailable for multinomial simulation. The conditional
and marginal choices agree for these fixed-effect fits.

Use simulation-rank residuals to check how one category indicator
compares with its simulated values. This example selects the
frugivore contrast of the `diet` response.

```r
ranks <- residuals(fit, type = "simulation_rank", scale = "uniform",
                   nsim = 49, seed = 81, trait = "diet:frugivore")
head(ranks)
```

```julia
ranks = residuals(fit; type = :simulation_rank, scale = :uniform,
                  nsim = 49, seed = 81, response = "diet:frugivore")
diagnostic_table(ranks)
```

The default exact quantile report marks measured multinomial contrasts
as `unsupported_family`. An unordered outcome has no category order for
that calculation. Simulation ranks use the binary contrasts, which
share one categorical draw within an observation. Each retained
unmeasured outcome still gets `missing_response`. The filter determines
which rows receive the seeded tie-breaking uniforms, so filtering a
completed report can give different values from selecting the contrast
in the `residuals` call.

To draw the Q–Q plot, ask for simulation ranks explicitly.

```r
figure <- predictive_check(fit, residual_type = "simulation_rank",
                           nsim = 49, seed = 81)
print(figure)
```

```julia
figure = predictive_check(fit; residual_type = :simulation_rank,
                          nsim = 49, seed = 81)
figure
```

Each panel shows one category contrast. Use `diagnostic_table(figure)`
in Julia to see the fitted row IDs and which rows were omitted from the
points. The exact Q–Q plot cannot be drawn for this family. In pinned R
it errors when the plot builds. In Julia the call reports the issue
and asks for the simulation-rank option.

Use `type = "stat_grouped"` in R or `type = :stat_grouped` in Julia
to compare the observed indicator statistic with its simulated median
and interval. Use `dens_overlay` to draw observed and simulated
indicator densities. Both plots exclude missing outcomes from the
observed statistics. Count rootograms require a count response.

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
| Dispersion **structure** | per-species by default (`disp.formula = NULL`) | shared scalar by default; per-species via the grouped fitters | route Julia through `fit_*_gllvm_grouped(Y; K, group = 1:p)`, **or** set gllvm `disp.formula = ~1` |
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
`missing_response = true` for Gaussian): trait means are taken over observed
cells and masked cells are excluded from the likelihood. A masked Gaussian
bridge fit still refuses confidence intervals (`ci_method` other than
`"none"`), `reml = true`, `X`, and `X_lv` with an `ArgumentError`.
From R, `gllvmTMB(..., engine = "julia")` refuses a Gaussian fit with masked
responses (gllvmTMB #1840 was closed with that refusal kept until alpha is
estimated jointly). The default `engine = "tmb"` does fit Gaussian data with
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

### [Inspect a family before fitting](@id paired-constructor-only-families)

Pinned R and Julia both let you construct these families and inspect
their parameters. For a Gamma mixture, `p_extreme` gives the weight of
the component with the larger mean. Both fitters refuse this descriptor
on the ordinary wide and long formula paths.

```r
descriptor <- gamma_mix(link = "log", p_extreme = 0.23)
stopifnot(descriptor$family == "gamma_mix", descriptor$link == "log",
          descriptor$p_extreme == 0.23)

wide <- data.frame(unit = 1:4, a = c(2, 4, 3, 7), b = c(3, 5, 8, 4))
long <- data.frame(unit = rep(wide$unit, 2),
                   response = rep(c("a", "b"), each = 4),
                   value = c(wide$a, wide$b))
wide_error <- tryCatch(
  gllvmTMB(responses(a, b) ~ 1, data = wide, unit = "unit", family = descriptor),
  error = conditionMessage
)
long_error <- tryCatch(
  gllvmTMB(value ~ 0 + response, data = long, response = "response",
           unit = "unit", family = descriptor),
  error = conditionMessage
)
stopifnot(grepl("Unsupported family", wide_error), grepl("Unsupported family", long_error))
```

```julia
using GLLVModels

descriptor = gamma_mix(link = "log", p_extreme = 0.23)
@assert family(descriptor) == (; family = "gamma_mix", link = "log", p_extreme = 0.23)

wide = (; unit = 1:4, a = [2, 4, 3, 7], b = [3, 5, 8, 4])
long = (; unit = repeat(wide.unit, 2),
         response = repeat(["a", "b"]; inner = 4),
         value = [wide.a; wide.b])
wide_error = try
    gllvm(:(responses(a, b) ~ 1), wide; unit = :unit, family = descriptor)
catch err
    sprint(showerror, err)
end
long_error = try
    gllvm(:(value ~ 0 + response), long; response = :response, unit = :unit, family = descriptor)
catch err
    sprint(showerror, err)
end
@assert occursin("Unsupported family", wide_error) && occursin("Unsupported family", long_error)
```

For the former Poisson-link Delta wrapper calls, the corresponding
ordinary Julia requests use `delta_gamma(link1 = "logit", type = "poisson-link")`
or `delta_lognormal(link1 = "logit", type = "poisson-link")`.
The multivariate fits for those descriptors also refuse the request.
See [constructor-only families](response-families.md#constructor-only-families)
for the list of available descriptors.

#### Inspect links for zero-truncated counts

Both R constructors record a requested non-log link for inspection.
The ordinary fits require the log link. In Julia, use the explicit
`rule = :gllvmtmb` constructor option to follow this distinction.

```r
descriptor <- truncated_nbinom2(link = "identity")
descriptor$link
```

```julia
descriptor = truncated_nbinom2(link = "identity", rule = :gllvmtmb)
family(descriptor).link
```

For a fit, call `truncated_nbinom2()` or `truncated_poisson()` with
their default log link. Julia's default constructor rule checks the
fitting link when it constructs the family.

### [Compare Gaussian loading penalties](@id paired-formula-ridge-path)

Use a [complete Gaussian table](assets/ridge-path-gaussian.csv) with a
response-specific intercept and a unit-level latent term with
`unique = false`. Each positive `tau` is a loading penalty scale.
A smaller scale gives stronger shrinkage, and `Inf` fits ordinary ML.
The path retains repeated scales and returns the unpenalized
likelihood at each fitted point.

```r
library(gllvmTMB)

wide <- read.csv("ridge-path-gaussian.csv")
long <- data.frame(unit = rep(wide$unit, each = 3),
                   response = rep(c("c", "a", "b"), nrow(wide)),
                   value = as.vector(t(wide[c("c", "a", "b")])))
grid <- c(2, 0.5, Inf, 2)
control <- gllvmTMBcontrol(se = FALSE, optArgs = list(
  control = list(rel.tol = 1e-12, x.tol = 1e-11)
))
wide_path <- ridge_path(
  responses(c, a, b) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  wide, gaussian(), unit = "unit", tau = grid, control = control, silent = TRUE
)
long_path <- ridge_path(
  value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
  long, gaussian(), unit = "unit", trait = "response", tau = grid, control = control,
  silent = TRUE
)
stopifnot(all(wide_path$convergence == 0L), all(long_path$convergence == 0L))
stopifnot(max(abs(wide_path$logLik_at_map - long_path$logLik_at_map)) < 1e-5)
print(wide_path$logLik_at_map[seq(1, nrow(wide_path), by = 3)], digits = 12)
```

```julia
using GLLVModels, DelimitedFiles, Distributions

raw, _ = readdlm("ridge-path-gaussian.csv", ',', Float64; header = true)
wide = (; unit = Int.(raw[:, 1]), a = raw[:, 2], b = raw[:, 3], c = raw[:, 4])
long = (; unit = repeat(wide.unit; inner = 3),
         response = repeat(["c", "a", "b"], length(wide.unit)),
         value = vec(permutedims(hcat(wide.c, wide.a, wide.b))))
grid = [2, 0.5, Inf, 2]
wide_path = ridge_path(
    :(responses(c, a, b) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    wide, Normal(); unit = :unit, tau = grid,
)
long_path = ridge_path(
    :(value ~ 0 + response + latent(0 + response | unit, d = 1, unique = false)),
    long; family = Normal(), unit = :unit, response = :response, tau = grid,
)
@assert all(iszero, wide_path.convergence) && all(iszero, long_path.convergence)
@assert maximum(abs, wide_path.logLik_at_map - long_path.logLik_at_map) < 1e-5
println(wide_path.logLik_at_map[1:3:end])
```

Use `print(wide_path)` in R or `display(wide_path)` in Julia to see
the table and the per-response stability classification. A converged
`Inf` fit gives a relative change from the largest finite scale.
Otherwise the classification uses the last two finite scales when
available. Use `GLLVModels.ridge_path_verdict(wide_path)` to read
the classifications as data in Julia.

In the report, `trait` carries the response name. Rows within a scale
follow the wide formula's response order or the fitted long label
order. Compare response-specific loadings by name. Julia also accepts
an explicit vector of unit weights on complete tables. The
[absolute loading and likelihood report](se-profile-machinery.md#formula-loading-ridge)
describes the difference between the formula and matrix calls.

The [covariance figure guide](covariance-correlation.md#draw-the-fitted-covariance)
pairs the three plotting calls. Julia keeps access to the same plotted rows
while providing SVG display.

### [Compare paired phylogenetic covariances](@id paired-two-psi-comparisons)

Fit a Gaussian `phylo_latent(..., unique = true)` model on the
[replicated response data](assets/two-psi-gaussian.csv). The phylogenetic
covariance combines shared loadings and response-specific variances.
The ordinary cluster term adds independent response variances.

The diagonal comparison drops the phylogenetic loadings. The full
comparison allows both sources to have unstructured response covariance.
It requires the same unit and cluster column, so the example takes one
visit per cluster and fixes the observation SD at 0.3 for both fits.

```r
library(gllvmTMB)

wide <- read.csv("two-psi-gaussian.csv")
labels <- c("first", "second", "third")
groups <- sort(unique(wide$cluster))
K <- 0.72^abs(outer(seq_along(groups), seq_along(groups), "-"))
dimnames(K) <- list(groups, groups)
long <- data.frame(
  unit = rep(wide$unit, each = 3), cluster = rep(wide$cluster, each = 3),
  response = factor(rep(labels, nrow(wide)), levels = labels),
  value = as.vector(t(wide[labels]))
)
control <- gllvmTMBcontrol(optArgs = list(control = list(
  rel.tol = 1e-8, x.tol = 1e-8, eval.max = 4000L, iter.max = 2500L
)))
fit_wide <- gllvmTMB(
  responses(first, second, third) ~ 1 +
    phylo_latent(cluster, d = 1, unique = TRUE, vcv = K) + indep(1 | cluster),
  wide, unit = "unit", cluster = "cluster", control = control, silent = TRUE
)
form <- value ~ 0 + response +
  phylo_latent(cluster, d = 1, unique = TRUE, vcv = K) + indep(0 + response | cluster)
fit_long <- gllvmTMB(
  form, long, response = "response", unit = "unit", cluster = "cluster",
  control = control, silent = TRUE
)
diagonal <- compare_indep_vs_two_psi(fit_long)
full <- compare_dep_vs_two_psi(gllvmTMB(
  form, subset(long, endsWith(unit, "-1")), response = "response",
  unit = "cluster", cluster = "cluster", known_sigma_eps = 0.3,
  control = control, silent = TRUE
))
stopifnot(abs(as.numeric(logLik(fit_wide) - logLik(fit_long))) < 1e-5,
          is.finite(diagonal$lrt$chi2), is.finite(full$lrt$chi2))
print(c(diagonal$lrt$chi2, full$lrt$chi2), digits = 12)
```

```julia
using GLLVModels, DelimitedFiles

raw, _ = readdlm("two-psi-gaussian.csv", ',', Any; header = true)
labels = ["first", "second", "third"]
wide = (; unit = String.(raw[:, 1]), cluster = String.(raw[:, 2]),
          first = Float64.(raw[:, 3]), second = Float64.(raw[:, 4]),
          third = Float64.(raw[:, 5]))
groups = sort(unique(wide.cluster))
K = [0.72^abs(i - j) for i in eachindex(groups), j in eachindex(groups)]
long = (; unit = repeat(wide.unit; inner = 3), cluster = repeat(wide.cluster; inner = 3),
         response = repeat(labels, length(wide.unit)),
         value = vec(permutedims(hcat(wide.first, wide.second, wide.third))))
fit_wide = gllvm(
    :(responses(first, second, third) ~ 1 +
      phylo_latent(cluster, d = 1, unique = true, vcv = K) + indep(1 | cluster)),
    wide; unit = :unit, kernel_env = (; K),
)
form = :(value ~ 0 + response +
         phylo_latent(cluster, d = 1, unique = true, vcv = K) + indep(0 + response | cluster))
fit_long = gllvm(form, long; response = :response, unit = :unit, kernel_env = (; K))
diagonal = compare_indep_vs_two_psi(fit_long)
keep = endswith.(long.unit, "-1")
first_visit = map(x -> x[keep], long)
full = compare_dep_vs_two_psi(gllvm(
    form, first_visit; response = :response, unit = :cluster, kernel_env = (; K),
    sigma_eps_fixed = 0.3,
))
@assert abs(loglikelihood(fit_wide) - loglikelihood(fit_long)) < 1e-5
@assert all(isfinite, [only(diagonal.lrt.chi2), only(full.lrt.chi2)])
println([only(diagonal.lrt.chi2), only(full.lrt.chi2)])
```

The agreement table reports separate relative RMSEs for the two covariance
sources. The threshold is a descriptive screen. The chi-square reference
for the diagonal comparison is approximate, and a boundary flag calls
for caution. Use the same phylogenetic covariance for an interpretable
nested-model test.

### [Bootstrap unit-level covariance](@id paired-bootstrap-sigma)

An independent Gaussian rank-one fit gives one unit-level covariance.
Use `bootstrap_Sigma` to redraw the units and refit the model. The R report
can include covariance, correlation and communality in the same call.
The Julia example requests that report explicitly on the wide fit.

Both examples check that the wide and long formulas give the same fitted
likelihood. Eight bootstrap refits illustrate the output shape. The warning
and the returned coverage ceiling show why this count is too small for
an 80% percentile interval.

```r
library(gllvmTMB)

unit <- seq_len(100L)
z <- sin(unit)
wide <- data.frame(unit, a = 0.5 + 0.8*z + 0.45*cos(3*unit),
                   b = -0.3 + 0.5*z + 0.65*cos(5*unit),
                   c = 1 - 0.65*z + 0.35*sin(11*unit))
long <- data.frame(unit = rep(unit, each = 3),
                   response = rep(c("a", "b", "c"), length(unit)),
                   value = as.vector(t(wide[c("a", "b", "c")])))
wide_fit <- gllvmTMB(responses(a,b,c) ~ 1 + latent(1 | unit,d=1,unique=FALSE),
                     wide, unit="unit")
long_fit <- gllvmTMB(value ~ 0 + response + latent(0 + response | unit,d=1,unique=FALSE),
                     long, response="response", unit="unit")
stopifnot(abs(as.numeric(logLik(wide_fit)) - as.numeric(logLik(long_fit))) < 1e-6)

report <- bootstrap_Sigma(wide_fit, level="unit", what=c("Sigma","R","communality"),
                           n_boot=8, conf=0.8, seed=19, progress=FALSE)
print(c(report$point_est$Sigma_B[1,1], report$ci_upper$Sigma_B[1,1],
        report$coverage_ceiling, report$n_failed))
```

```julia
using GLLVModels

unit = 1:100
z = sin.(unit)
wide = (; unit, a = 0.5 .+ 0.8z .+ 0.45cos.(3unit),
         b = -0.3 .+ 0.5z .+ 0.65cos.(5unit),
         c = 1 .- 0.65z .+ 0.35sin.(11unit))
long = (; unit = repeat(unit; inner=3), response = repeat(["a","b","c"], length(unit)),
         value = vec(permutedims(hcat(wide.a, wide.b, wide.c))))
wide_fit = gllvm(:(responses(a,b,c) ~ 1 + latent(1 | unit,d=1,unique=false)),
                 wide; unit=:unit)
long_fit = gllvm(@formula(value ~ 1), long; response=:response, unit=:unit, K=1)
@assert isapprox(loglikelihood(wide_fit), loglikelihood(long_fit); atol=1e-6, rtol=0)

report = bootstrap_Sigma(wide_fit; rule=:gllvmtmb, level=:unit, what=(:Sigma,:R,:communality),
                         n_boot=8, conf=0.8, seed=19, progress=false)
println([report.point_est.Sigma_B[1,1], report.ci_upper.Sigma_B[1,1],
         report.coverage_ceiling, report.n_failed])
```

The unit covariance uses the fitted latent loadings and excludes
observation error. In the checked rank-one model with no unique
variance, the unit-tier communality is one by construction. The
[native covariance bootstrap](derived-confidence-intervals.md#bootstrap-unit-covariance)
is also available when the target is the full fitted observation covariance.

### [Fit recorded cover with zeros and ones](@id paired-tab-cover)

Use tail-adjusted beta when measurements below a known cutoff are recorded
as zero and measurements above one minus that cutoff are recorded as one.
Use `zi_tab` if the model also needs a separate source of zeros. Here a
[cover sample](assets/tab-cover.tsv) supplies two columns for the wide example.
The long version fits the same response-specific means and precisions.
The [second sample](assets/zitab-cover.tsv) has extra zeros.

```r
library(gllvmTMB)

cover <- read.delim("tab-cover.tsv")
wide <- data.frame(unit = cover$unit, a = cover$value, b = rev(cover$value))
long <- data.frame(unit = rep(wide$unit, 2),
                   response = rep(c("a", "b"), each = nrow(wide)),
                   value = c(wide$a, wide$b))
wide_fit <- gllvmTMB(responses(a, b) ~ 1, wide, unit = "unit",
                     family = tab(delta = 0.15))
long_fit <- gllvmTMB(value ~ 0 + response, long,
                     response = "response", unit = "unit", family = tab(delta = 0.15))
stopifnot(abs(as.numeric(logLik(wide_fit)) - as.numeric(logLik(long_fit))) < 1e-6)

extra_zero <- read.delim("zitab-cover.tsv")
zero_fit <- gllvmTMB(value ~ 1, extra_zero, response = "response",
                     unit = "unit", family = zi_tab(delta = 0.10))
result <- c(logLik(long_fit), logLik(zero_fit), mean(fitted(zero_fit)))
print(as.numeric(result))
```

```julia
using DelimitedFiles, GLLVModels

raw, _ = readdlm("tab-cover.tsv", '\t', Any; header = true)
value = Float64.(raw[:, 3])
wide = (; unit = Int.(raw[:, 1]), a = value, b = reverse(value))
long = (; unit = repeat(wide.unit, 2),
         response = repeat(["a", "b"]; inner = length(wide.unit)),
         value = [wide.a; wide.b])
wide_fit = gllvm(:(responses(a, b) ~ 1), wide; unit = :unit,
                 family = tab(delta = 0.15))
long_fit = gllvm(:(value ~ 0 + response), long; response = :response,
                 unit = :unit, family = tab(delta = 0.15))
@assert isapprox(loglikelihood(wide_fit), loglikelihood(long_fit); atol = 1e-6, rtol = 0)

raw_zi, _ = readdlm("zitab-cover.tsv", '\t', Any; header = true)
extra_zero = (; unit = Int.(raw_zi[:, 1]), response = string.(raw_zi[:, 2]),
              value = Float64.(raw_zi[:, 3]))
zero_fit = gllvm(:(value ~ 1), extra_zero; response = :response,
                 unit = :unit, family = zi_tab(delta = 0.10))
result = [loglikelihood(long_fit), loglikelihood(zero_fit),
          sum(fitted(zero_fit)) / nobs(zero_fit)]
println(result)
```

`fitted(fit)` gives the expected recorded cover. On the logit scale,
`predict(fit; type = :link)` in Julia and `predict(fit, type = "link")` in R
give the underlying beta mean predictor. The Julia formulas above support
fixed effects and complete predictors. See the [family reference](response-families.md#tail-adjusted-beta-cover)
for missing responses, weighting and post-fit calls.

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
  by a constant does not scale `loglik` by that constant.
- **Per-trait nuisance-parameter intervals** — grouped NB2/NB1/Beta/Gamma CIs
  are supported; grouped Tweedie and per-trait ordinal-cutpoint CI endpoints
  remain unavailable.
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
  with its own scale (`exp(log_sd_phy_diag[t])` in the phylo_diag block of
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

- **Using observed curvature:** NB1 (grouped route), `truncated_nbinom2`,
  `Exponential`, `DeltaGamma`, **`Gamma`** through
  `fit_gllvm(Y; family = Gamma())` — and, as of 2026-08-28, the
  shared **Tweedie** route (`fit_tweedie_gllvm`) and **`Binomial`/probit**.
  TMB obtains observed curvature by differentiating the joint negative
  log-likelihood for each family.
- **Still using the Fisher weight:** only **GP-1**. A minority of tested examples
  fail badly under observed curvature, so GP-1 retains Fisher curvature. A
  log-likelihood from GP-1 will not match `gllvmTMB` to machine precision.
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
  has a fixed-effects interface for matrix and long data. The quoted
  `responses(...)` Gaussian table route above covers a single latent term.
  See [Structured-term fitting](structured-term-fitting.md) for other
  quoted formulas and their current limits.
- **R bridge (`engine = "julia"`)** — the bridge supports documented
  models and summaries described above. Remaining extensions include
  covariates together with missing responses, mixed-family covariates and
  intervals, masked confidence intervals, structured dependence, and broader
  post-fit methods. Use the family-specific descriptions above to distinguish
  available intervals from those still unsupported.
