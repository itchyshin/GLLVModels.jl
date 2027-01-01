# Tutorial: general-model interface tour

This is a reference tour of the general latent-variable model interface. It is
not one serial, copy-and-run analysis: later sections deliberately use symbolic
data names (`Y`, `N`, `Yb`, `Yp`, `Yc`, and `Yo`) whose required support is described
next to each family. Do not run the snippets as one workflow or substitute an
undefined matrix into them.

If you are new to the package, choose a complete, defined-data route first:

- **General latent-variable question:** [General latent-variable first fit](quickstart.md)
  simulates a Gaussian `p × n` response matrix and fits it end to end.
- **Phylogenetic comparative question:** [First phylogenetic Gaussian model](vignettes/phylogenetic-gllvm.md)
  supplies both a tree and an aligned continuous trait vector.
- **Community or species-distribution question:** [First community abundance model](vignettes/community-abundance.md)
  supplies a count matrix and a Poisson community fit.

Return here after that first fit to identify a response family, an interface,
or a supported extension. The matrix convention for the multivariate snippets
is **`Y` is `p × n`**: `p` species or responses (rows) by `n` sites or
observations (columns).

The snippets use family markers such as `Poisson()` and `Normal()` from
Distributions.jl, which is a separate package. Install it once with
`import Pkg; Pkg.add("Distributions")` before running them.

```julia
using GLLVModels, Distributions, Random
```

## 1. Core family interfaces

The most direct entry is the **unified** `fit_gllvm`, which dispatches on a
`Distributions.jl` family marker (the GLM.jl convention) and forwards `K` and any
family-specific keywords to the underlying fitter:

```julia
fit = fit_gllvm(Y; family = Poisson(), K = 2)   # counts, log link, Laplace marginal
```

`fit_gllvm` dispatches `Normal()`, `Poisson()`, `Binomial()`,
`NegativeBinomial()`, `Beta()`, `Gamma()`, `Exponential()`, and `Ordinal()`.
Each is equivalently reachable through its **family-specific driver**, which is
where the family-specific keyword arguments live:

```julia
fp = fit_poisson_gllvm(Y; K = 2)                       # Poisson (counts)
fn = fit_nb_gllvm(Y; K = 2)                            # NB2: Var = μ + μ²/r
fb = fit_binomial_gllvm(Y; K = 2, N = N)               # Binomial, N = trial counts
fβ = fit_beta_gllvm(Yp; K = 2)                         # Beta, proportions in (0,1)
fg = fit_gamma_gllvm(Yc; K = 2)                        # Gamma, positive continuous
fe = fit_exponential_gllvm(Yc; K = 2)                  # Exponential (no dispersion)
fo = fit_ordinal_gllvm(Yo; K = 2)                      # ordered categories 1:C
```

`fit_binomial_gllvm` takes `N` (a `p×n` integer matrix of trial counts; default
all-ones = Bernoulli). The default links are the canonical ones — `LogLink()`
for counts / positive continuous, `LogitLink()` for Binomial / Beta / Ordinal —
and can be overridden with `link = ...` (`LogitLink`, `ProbitLink`,
`CLogLogLink`, `LogLink`, `IdentityLink`). For ordered categories the cumulative
link can be switched to probit: `fit_ordinal_gllvm(Yo; K = 2, link = ProbitLink())`.

For Binomial covariate fits, a table can combine a named response-coefficient
prior with the existing blanket loading ridge. Formula terms supply the
coefficient names, and `scale = "link"` states that Normal and Student-t
densities apply on the model's link scale. With `lambda = 4`, the loading
penalty remains `0.5 * lambda * sum(abs2, Lambda)`:

```@example prior-table
using GLLVModels, Random, Distributions
using StatsModels: @formula

rng = Random.MersenneTwister(42)
Y_prior = Int.(rand(rng, 4, 40) .< 0.35)
x_prior = randn(rng, 40)
prior_data = (temperature = x_prior,)
response_names = ["species_a", "species_b", "species_c", "species_d"]
priors = (;
    prior = ["normal(0,2.5)", "normal(0,1.5)", "ridge(4)"],
    class = ["fixef", "fixef", "loading"],
    coef = ["temperature", "species_a", "all"],
    dpar = ["mu", "mu", "mu"],
    scale = ["link", "link", "loading_coef"])
prior_fit = gllvm(@formula(y ~ 1 + temperature), Y_prior, prior_data;
                  family = Binomial(), K = 1, priors = priors,
                  response_names = response_names,
                  iterations = 120, newton_maxiter = 100)
prior_fit.prior_metadata.resolved_targets
prior_fit.prior_metadata.fixed_effect_penalty
prior_fit.prior_metadata.loading_penalty
prior_fit.prior_metadata.total_objective
```

`student_t(location, scale, df)` is also available for named coefficients. A
`fixef` selector can name either a shared covariate coefficient or a
response-specific intercept. For wide matrices, pass `response_names` in row
order; direct calls default to `trait_1`, …, `trait_p`. The long-format formula
method uses its sorted species levels. This table route is currently limited to
Binomial Laplace fits and, experimentally, eligible loadings-only binomial AGHQ fits; `fit_gllvm_cov` accepts the same table and explicit
`coefficient_names` and `response_names` vectors. Prior fits retain the
unpenalized data `loglik` separately from the
penalties. `confint` refuses these fits because their penalized curvature is
not calibrated uncertainty; refit without priors for ordinary likelihood
intervals. Other families and fitting routes reject the table rather than
ignoring it.

For binomial counts that are **over-dispersed** relative to `Binomial(N, μ)`, the
beta-binomial lets the per-trial success probability itself vary
(`p ~ Beta(μφ, (1−μ)φ)`), jointly estimating the Beta precision `φ`:

```julia
fbb = fit_gllvm(Yb; family = BetaBinom(), K = 2, N = N)  # per-species φ → fbb.φ is length p
fbs = fit_beta_binomial_gllvm(Yb; K = 2, N = N)          # one shared φ
```

`N` is a `p×n` matrix of trial counts; as `φ → ∞` the family reduces to
`Binomial(N, μ)`. Links: `LogitLink()` (default), `ProbitLink()`, `CLogLogLink()`.
Through `fit_gllvm` (and `gllvm`) `N` is **required** — at `N = 1` the family
collapses to `Bernoulli(μ)` and `φ` cannot be identified — while the named fitters
keep their all-ones default. The marker's own `φ` argument is inert, so
`BetaBinom()` is the usual call.

Two negative-binomial variances are available. The default `fit_nb_gllvm` is
**NB2** (quadratic, `Var = μ + μ²/r`); `fit_nb1_gllvm` is **NB1** (linear,
`Var = μ(1 + φ)`, quasi-Poisson-like) for communities whose overdispersion grows
proportionally with the mean:

```julia
f2 = fit_nb_gllvm(Y;  K = 2)    # NB2, dispersion r (shared)
f1 = fit_nb1_gllvm(Y; K = 2)    # NB1, dispersion φ (shared); Var = μ(1+φ)
```

NB1 also has a marker, so it goes through the unified entry point and the
`@formula` front end. Both default to **per-species** `φ`; the marker's own `φ`
argument is inert (dispersion is always estimated), so `NB1()` is the usual call:

```julia
fit_gllvm(Y; family = NB1(), K = 2)               # per-species φ → NB1GroupedFit
gllvm(@formula(y ~ 1), Y, site_data; family = NB1(), K = 2)   # same fit
```

For biomass / abundance with exact zeros and continuous positives, **Tweedie**
(compound Poisson–Gamma, `1 < p < 2`) fits the power mean–variance model
directly, estimating both the dispersion `φ` and the power `p`:

```julia
ft = fit_tweedie_gllvm(Y; K = 2)    # Tweedie; fitted φ and power p
ft.φ, ft.p
```

For continuous responses with occasional gross outliers, **Student-t** is an
outlier-robust drop-in for `Normal()` on the identity link — the heavy tail bounds
each cell's influence, so a few extreme values barely move `β̂`. The degrees of
freedom `ν` sets the tail weight. A finite positive value on the marker fixes
it; the empty marker requests estimation. The scale `σ` is estimated:

```julia
fit_gllvm(Y; family = StudentTFamily(4.0), K = 2)   # ν = 4; fitted σ
fit_gllvm(Y; family = StudentTFamily(), K = 2)      # estimate ν and σ
gllvm(@formula(y ~ 1), Y, site_data; family = StudentTFamily(4.0), K = 2)
```

Student-t is a no-X surface for now: covariates and row effects are not admitted.

For counts that are under- or over-dispersed relative to Poisson,
**Conway–Maxwell–Poisson** estimates a shared dispersion exponent `ν`
(`ν = 1` ⇒ Poisson). The marker's `ν` is a tag payload (always estimated) —
unlike a numeric Student-t marker, whose `ν` fixes the degrees of freedom:

```julia
fit_gllvm(Y; family = COMPoisson(), K = 2)          # ν estimated
fit_gllvm(Y; family = COMPoisson(2.0), K = 2)       # same fit — marker ν never read
gllvm(@formula(y ~ 1), Y, site_data; family = COMPoisson(), K = 2)
```

COM-Poisson is a no-X surface: covariates and row effects are not admitted.
The twin has no CMP family, so there is no R-parity claim.

For proportions / cover in `[0,1]` with point masses at **0 and 1**,
**ordered-beta** (Kubinec 2023) estimates shared cutpoints `c0 < c1` and a
shared Beta precision `φ`. All three marker fields are tag payloads (always
estimated) — they are not Ordinal's `τ₁ = 0` pin:

```julia
fit_gllvm(Y; family = OrderedBeta(), K = 2)                 # c0, c1, φ estimated
fit_gllvm(Y; family = OrderedBeta(0.0, 2.0, 3.0), K = 2)    # same fit — tags never read
gllvm(@formula(y ~ 1), Y, site_data; family = OrderedBeta(), K = 2)
```

Ordered-beta is a no-X surface: covariates and row effects are not admitted.
The twin has no ordered-beta family, so there is no R-parity claim.

For **NB1, Beta, and the beta-binomial**, `fit_gllvm` defaults to
**per-species** dispersion (matching gllvmTMB). Shared dispersion remains available
via the named fitters `fit_nb1_gllvm` / `fit_beta_gllvm` /
`fit_beta_binomial_gllvm`. **NB2** defaults to one shared `r` (`NBFit`); pass
`disp_group = :species` for per-species `r`. The formula call `gllvm(@formula(y ~ 1), ...)`
fits one dispersion per species for **NB2 and Gamma** too, as gllvmTMB does. Other dispersion families
still default to one shared parameter; to vary by species (or by groups —
gllvm's `disp.group`), use
`disp_group = :species` on `fit_gllvm`, or the matching `_grouped` driver with a
length-`p` `group` vector (default `1:p`):

```julia
fit_gllvm(Y; family = NegativeBinomial(), K = 2) # NB2 shared r (default)
fit_gllvm(Y; family = NegativeBinomial(), K = 2, disp_group = :species) # NB2 per-species r
fit_nb_gllvm(Y; K = 2)                           # NB2 shared r (named)
fit_nb_gllvm_grouped(Y;  K = 2, group = group)   # NB2 r per custom group
fit_gllvm(Y; family = NB1(), K = 2)              # NB1 per-species φ (default)
fit_nb1_gllvm_grouped(Y; K = 2)                  # NB1 φ, default per-species
fit_beta_gllvm_grouped(Yp;    K = 2)             # Beta precision φ per species
fit_gllvm(Yb; family = BetaBinom(), K = 2, N = N) # beta-binomial per-species φ (N required)
fit_gamma_gllvm_grouped(Yc;   K = 2)             # Gamma shape α per species
fit_tweedie_gllvm_grouped(Y;  K = 2)             # Tweedie φ per species (shared power p)
```

For an intercept-only NB2 model, the formula interface retains the generic
fitter's **per-species size** parameters:

```julia
site_data = (site = collect(1:size(Y, 2)),)
f_formula = gllvm(@formula(y ~ 1), Y, site_data;
    family = GLLVModels.NegativeBinomial(), K = 2, g_tol = 1e-7, iterations = 800)
```

The `1` means a separate intercept for each species; `K` gives the latent rank.
Every supplied table column must have one entry per column of `Y`, even if the
formula does not use it. An empty `NamedTuple()` is also valid when there are no
covariates. The long-format call `gllvm(@formula(y ~ 1), long_data; ...)` sorts
species and site keys and requires a complete, duplicate-free grid. The original
NB2 data qualification checks both shapes against the native model; broader formula
models and the public R bridge still require separate qualification.

For supported ordinary Gaussian, Poisson and NB2 fits, `optimizer = :lbfgs` or
`:bfgs` selects the outer solver. This changes the numerical method while
keeping the response family and dispersion specification fixed. For example,
the formula call above can use `optimizer = :bfgs` and then
`optimizer_info(f_formula)` reports the method and any outer stages. Explicit
selection is not yet forwarded through profile or bootstrap refits; those
interval methods require a fit made with the default `optimizer = nothing`.

To compare methods from the same point, keep the response, family, rank, and
both starting values fixed:

```julia
Y_count = [1 0 3 2 0 1 4 0 2 1 0 3;
           0 2 1 0 3 1 0 4 1 0 2 1;
           2 1 0 3 1 0 2 1 4 0 1 2]
K_count = 1
β_start = [0.1, -0.1, 0.2]
Λ_start = reshape([0.12, -0.06, 0.08], 3, K_count)

f_lbfgs = fit_gllvm(Y_count; family = Poisson(), K = K_count,
    β_init = β_start, Λ_init = Λ_start, optimizer = :lbfgs)
f_bfgs = fit_gllvm(Y_count; family = Poisson(), K = K_count,
    β_init = β_start, Λ_init = Λ_start, optimizer = :bfgs)
@show f_lbfgs.converged f_bfgs.converged
@show f_lbfgs.loglik f_bfgs.loglik
optimizer_info(f_lbfgs)
optimizer_info(f_bfgs)
```

Read each convergence flag and likelihood; an optimizer change can lead to a
different local optimum. The default per-trait NB2 formula route keeps its
species-specific dispersion under either method. Gaussian `mask` and `offset`
fits also use the selected method for both their warm-start and observed-data
solves, and retain both in `optimizer_info`.

For continuous Gaussian data with **unequal residual variance across species**
(heteroscedastic; gllvm's default), `fit_gaussian_pervar_gllvm` estimates a
separate variance per species instead of the single shared `σ_eps` of
`fit_gaussian_gllvm`:

```julia
fpv = fit_gaussian_pervar_gllvm(Y; K = 2)   # per-species residual variances
```

For fixed effects, pass a complete `X` design of shape `(p, n, q)`. The fitter
profiles its `q` coefficients by GLS, adds no implicit intercept, and returns
them in `coef(fpv)` for a fit made with that design. See the per-species Gaussian
section of [Response families](response-families.md) for a worked design. Its
explicit `fixed_residual_sd` option retains unique and total diagonal variances
separately when the model has a known residual scale; it does not change defaults.

Displaying any fit prints a summary (family, dimensions, log-likelihood, AIC,
convergence):

```julia
fp            # rich REPL summary
```

## 2. Zero-inflated and two-part families

When zeros are *more* frequent than the count family predicts, use a
zero-inflated or hurdle/delta model. These carry **two** linear predictors — an
occurrence/zero part (`βz`) and a positive/count part (`βc`, with loadings `Λc`).
Hurdle-Poisson and the Delta families are reachable through no-X `fit_gllvm`;
the others still have dedicated drivers:

```julia
# Zero-inflated (a structural-zero mixture)
fzip  = fit_zip_gllvm(Y;  K = 2)              # zero-inflated Poisson
fzinb = fit_zinb_gllvm(Y; K = 2)             # zero-inflated NB2 (shared r)
# fzinbx = fit_zinb_gllvm_cov(Y; X = X, K = 2)  # ZINB + shared site-X (γz/γc; Λz=0)
fzib  = fit_zib_gllvm(Y;  K = 2, N = 10)     # zero-inflated Binomial — N trials (Int)

# Hurdle (Bernoulli occurrence × zero-truncated positive count)
fhp = fit_gllvm(Y; family = HurdlePoisson(), K = 2)
# named fitter remains: fit_hurdle_poisson_gllvm
fhn = fit_gllvm(Y; family = HurdleNB(), K = 2)
# named fitter remains: fit_hurdle_nb_gllvm

# Delta / two-part continuous (occurrence × positive continuous)
fdl = fit_gllvm(Yc; family = DeltaLogNormal(), K = 2)  # Bernoulli × lognormal
fdg = fit_gllvm(Yc; family = DeltaGamma(), K = 2)      # Bernoulli × Gamma
# named fitters remain: fit_delta_lognormal_gllvm / fit_delta_gamma_gllvm
fbh = fit_gllvm(Yp; family = BetaHurdle(), K = 2)   # Bernoulli × Beta (point mass at 0)
# named fitter remains: fit_beta_hurdle_gllvm
```

Delta-lognormal, Delta-Gamma, Hurdle-Poisson, Hurdle-NB, and Beta-hurdle are
**no-X** surfaces on `fit_gllvm` / `gllvm(@formula(y ~ 1), …)`. The Delta
markers' `σ` / `α`, the Hurdle-NB marker's `r`, and the Beta-hurdle marker's
`φ` are tag payloads (always estimated); `HurdlePoisson()` is an empty marker.
Covariates and row effects are not admitted on these routes.

`fit_zib_gllvm` needs the number of trials `N` as a scalar `Int` (a shared trial
count for all entries). The two-part fits expose `βz` (occurrence/zero logits),
`βc` (positive-part intercepts), `Λc` (positive-part loadings), and the relevant
dispersion (`r` for ZINB / hurdle-NB, `σ` for delta-lognormal, `α` for
delta-Gamma).

## 3. Ordination and post-fit

All single- and two-part fits share one post-fit API. The headline ecology
summary is `ordination`, which returns site and species coordinates rotated
together for biplots:

```julia
o = ordination(fp, Y)        # the matrix passed to the fitter
o.sites                       # n×K site scores (principal rotation of scores)
o.species                     # p×K species loadings rotated with the same R
o.rotation                    # K×K rotation (SVD of centred site scores)
```

Use `o.sites` with `o.species` (or `ordiplot(fp, Y)`) so the biplot stays
internally consistent.

The loading-based accessors share a different default rotation (sign-fixed SVD
of the fitted loadings Λ):

```julia
getLV(fp, Y)                  # n×K conditional latent scores
getLoadings(fp)               # p×K species loadings (Λ R)
getLoadings(fp; rotate = false)   # raw fitted Λ
rotation(fp)                  # loading SVD rotation R (shared by the pair above)
```

Pair `getLV(fp, Y)` with `getLoadings(fp)` for loading-based biplots.

Latent factors are identified only up to a `K×K` orthogonal rotation. With
default `rotate = true`, `ordination` and `getLV` / `getLoadings` use **different**
canonical rotations, so `ordination(...).sites` is not generally equal to
`getLV(fp, Y)` and must not be combined with `getLoadings(fp)`. Pass
`rotate = false` on either path to work in the raw fitted orientation.

Fitted values come from `predict`, on the link or the response scale; `fitted` is
the response-scale shorthand:

```julia
predict(fp, Y; type = :link)        # linear predictor η = β + Λẑ
predict(fp, Y; type = :response)    # μ = linkinv(η) (e.g. exp(η) for counts)
fitted(fp, Y)                       # == predict(fp, Y; type = :response)
```

The standard goodness-of-fit check is the **Dunn–Smyth** randomized quantile
residual — approximately `N(0,1)` under a correct model and comparable across
families (a normal Q–Q plot is the usual diagnostic):

```julia
residuals(fp, Y)                    # Dunn–Smyth (default)
residuals(fp, Y; type = :pearson)   # Pearson, for comparison
```

For discrete families the Dunn–Smyth randomization draws on an RNG; pass a seeded
`rng` (e.g. `residuals(fp, Y; rng = MersenneTwister(1))`) to reproduce.

Information criteria come off a single fit; `bic` needs the site count passed
explicitly (the fit does not store the data):

```julia
aic(fp)                # 2k − 2·logLik
bic(fp, size(Y, 2))    # k·log(n_sites) − 2·logLik
```

### Choosing the number of latent dimensions

To choose `K`, `select_lv` sweeps `K = 1:Kmax`, fits each, and reports the
criteria:

```julia
sel = select_lv(Y; family = Poisson(), Kmax = 3)   # criterion = :bic_sites by default
sel.best_k; sel.best          # the chosen K and the fitted model at that K
sel.bic_sites; sel.aic        # criterion values for every accepted K
sel.attempts                  # every K tried, with a status and a reason
```

Lower is better. The default, `:bic_sites`, penalises each parameter by
`log(n)` with `n` the number of sites; `:bic` uses `log(p·n)`, the number of observed cells,
and picks fewer dimensions at small sample sizes; `:aic` tends to pick one
too many. In simulations with known `K` (Gaussian and Poisson responses,
30 to 300 sites, 10 or 20 species), `:bic_sites` recovered the true `K` most
often. Negative-binomial recovery is being re-measured on corrected fitting
code, so no rate is quoted for it yet.

A fit with more latent dimensions contains every fit with fewer, so its
log-likelihood can never be lower. `select_lv` therefore never chooses a `K`
whose fit threw an error, whose log-likelihood fell below a smaller `K`, or
whose loadings ran away (a trait's latent standard deviation above 10 on the
link scale, or, for binary data, one trait's loadings far larger than the
rest). Such a `K` is refitted once from the smaller solution when the family
allows it, and otherwise listed in `sel.attempts` with the reason. Binary
responses are the weak spot. Unpenalised fits beyond `K = 1` usually run away,
so for single-trial binary data the sweep adds a loading ridge
(`binary_ridge = 2`; `Inf` turns it off). With strong loadings the ridge finds
the true `K` far more often; with weak loadings it does not raise recovery but
never picks too many dimensions, and dimensions beyond `K = 1` are found
mainly with many sites. Read `sel.attempts` before trusting the choice.

Printing `sel` shows the table gllvmTMB's `select_lv` prints, with the same labels
(`*` marks the chosen row; `d` is `K`, `npar` the parameter count). For Gaussian data
with true rank 2 (6 traits, 150 sites):

```
GLLVModels latent-dimension selection (criterion = bic_sites, best K = 2)
   d npar    logLik      AIC      BIC     AICc conv pdHess
   1   13 -1183.645 2393.289 2455.720 2393.700 TRUE     NA
 * 2   18 -1032.949 2101.898 2188.341 2102.674 TRUE     NA
   3   22 -1030.958 2105.915 2211.568 2107.069 TRUE     NA
  pdHess = NA: not determined. It needs select_lv(...; pd_hessian = true) (one Hessian per K) and a fit type with a Wald route.
```

`AICc` is `AIC + 2k(k+1)/(n − k − 1)` with the same `n` (`p·n` observed cells) as `BIC`,
and `NA` when `n − k − 1 ≤ 0`; `conv` is the optimiser's convergence flag. `pdHess` is
`NA` ("not determined") by default, because it needs a Hessian per `K`; pass
`pd_hessian = true` to fill it (`TRUE` when the Wald observed information at the optimum
is usable). None of the three columns changes which `K` is chosen, and, unlike R, a
rank with `conv = FALSE` or `pdHess = FALSE` stays eligible, so read them before
trusting the choice.

If you leave `K` out of `fit_gllvm`, it runs this sweep (by default
`Kmax = min(5, p − 1)` and `:bic_sites` unless you pass `criterion`) and returns
the chosen fit with a one-line message.

!!! warning "The chosen K is an estimate"
    The number of latent dimensions is chosen from the same data the model is
    then fitted to. Intervals, p-values and tests from that fit are
    conditional on the chosen number and do not include uncertainty about it;
    when the top two candidates are close, treat the choice as uncertain.
    Species correlations, variance partitions and ordination axes all depend
    on the chosen number, and individual axes can change meaning when it
    changes. With a misspecified model the chosen number tends to grow with
    sample size, so read it as the dimensions the data support at this sample
    size, not as the number of true gradients.

### Comparing nested fits with `gllvm_anova`

`gllvm_anova` compares two or more fits of the same family, fitted to the same data,
one adjacent pair at a time. The fits are sorted by parameter count, and each step
gets a likelihood-ratio statistic, a degrees-of-freedom change and a status in the
`test` column. It is the Julia twin of gllvmTMB's `anova()` for a fitted model.

```julia
fits = [fit_gaussian_gllvm(Y; K = k) for k in 1:3]
tab = gllvm_anova(fits...)      # test = :chibar by default
tab.test, tab.pvalue            # status and p-value for each step
```

For Gaussian data with true rank 2 (6 traits, 150 sites):

```
Likelihood-ratio comparison of GLLVModels.jl fits

     model          d       npar     logLik   deviance         df        LRT       test    p.value
   Model 1          1          7 -1437.0197  2874.0394         NA         NA                    NA
   Model 2          2         12 -1108.0374  2216.0748        5.0   657.9646 chibar (q=5)        0.0
   Model 3          3         16 -1107.6783  2215.3566        4.0     0.7182 chibar (q=4)     0.6376
```

The `test` column says which reference distribution was used, and the printed `Notes:`
section (the `note` field) says why. The statuses are:

| `test` | Meaning |
|---|---|
| `chisq` | Latent rank unchanged and the parameter count grew: a plain chi-square test with `df` degrees of freedom. |
| `chibar (q=…)` | Latent rank grew by exactly one and the parameter count grew by exactly the `q = p − K` new loadings (`K` the smaller rank): a chi-bar-square p-value (see the warning below). |
| `chisq (requested)` | You passed `test = :chisq` at a rank step. The p-value is too large, so it understates the evidence. |
| `none` | You passed `test = :none`: the table is reported with no p-values. |
| `refused` | The step could not be classified; `pvalue` is `missing` and `note` gives the reason. |

A step is `refused`, not guessed, when the rank went up by one but the parameter count
did not change by the expected `p − K`, because something else (for example a
covariate effect) also changed. The call as a whole throws an `ArgumentError` for fewer
than two fits, fits of different types or families, fits with different numbers of
traits, two fits with the same parameter count, a `GaussianREMLFit` (REML
likelihoods are not comparable across fixed effects), a variational fit (`fit_*_gllvm_va`,
whose `loglik` is a lower bound), and an unknown `test`.

!!! warning "What `gllvm_anova` does and does not check"
    - **Same data and nesting are assumed, not checked.** A fit does not store its
      response or design, so `gllvm_anova` cannot see whether two fits used the same
      data or whether the smaller model's covariates are a subset of the larger's.
      Comparing fits to different data gives a meaningless statistic with no warning.
    - **It classifies a step from the parameter count and the latent rank only.** Two fits
      of the same type with the same rank are labelled `chisq` whatever differs between
      them. That is valid for ordinary fixed effects. It is not valid when the extra
      parameter is a variance component, a dispersion parameter or a zero-inflation
      probability tested against its boundary value: there the null sits on the edge of
      the parameter space and the plain chi-square p-value is too large. `gllvm_anova`
      cannot tell these cases apart, so do not read a `chisq` row as a boundary test.
      For a variance component use `variance_lrt`, which uses the chi-bar-square
      mixture for variances on the boundary, or a parametric bootstrap.
    - **The rank-step p-value is a rough guide, not a valid test.** When the latent rank
      goes from `K` to `K + 1`, the extra loading column is zero under the null and its
      direction is not identified, so Wilks' theorem fails and the null distribution is not
      a chi-bar-square mixture (Hayashi, Bentler and Yuan 2007; Drton 2009). The
      `chibar` row mirrors gllvmTMB's approximation of `q` independent boundary
      variances and carries the same caveat. To choose `K`, prefer `select_lv`
      (above) or a parametric bootstrap, and treat a small `chibar` p-value as
      a hint that the larger model may be needed, not as a calibrated test.

Information criteria do not need `gllvm_anova`: `aic(fit)` and `bic(fit, n)` work on
each fit, and `select_lv` tabulates them across `K`.

Finally, `simulate` draws a fresh response matrix from scalar-mean GLM-style,
Tweedie, and covariate fits (useful for posterior-predictive checks):

```julia
Ysim = simulate(fp, size(Y, 2))                 # p×n new draw
Ysim = simulate(fb, size(Y, 2))                 # Binomial reuses stored trials
```

## 4. Inference

The non-Gaussian family fits share one confidence-interval entry,
`confint(fit, Y; method = ...)`, with three flavours:

```julia
confint(fp, Y; method = :wald)                              # observed-information Wald
confint(fp, Y; method = :profile, parm = "beta[1]")         # LRT-inversion profile
confint(fp, Y; method = :bootstrap, n_boot = 500, parallel = true)  # parametric bootstrap
```

Wald is one finite-difference-Hessian solve (cheapest, locally quadratic);
profile inverts the likelihood-ratio test (respects skew); bootstrap resamples
from the fitted model (no quadratic assumption, but slowest). `parm` subsets
terms by name (`"beta[1]"`, `"Lambda[2,1]"`, `"r"`) or by group (`"beta"`,
`"Lambda"`); `N = N` supplies Binomial trial counts.

All three methods accept the scalar-μ GLM families (`PoissonFit`, `BinomialFit`,
`NBFit`, `BetaFit`, `GammaFit`, `ExponentialFit`), the two-part families
(`ZIPFit`, `ZINBFit`, `ZIBFit`, the hurdle/delta fits), `OrdinalFit`, and
`GllvmCovFit` when the fitted design is supplied as `X = X`. Structural rows are
narrower: `QuadraticFit` and `RowEffectFit` have Wald/profile intervals but no
bootstrap route, while species-covariate, fourth-corner, RRR, and constrained
ordination fits use dedicated Wald helpers because their designs are not stored
inside the fit object. (The Gaussian `GllvmFit` uses the separate `confint` /
`profile_ci` / `bootstrap_ci` interface — see [Confidence
intervals](confidence-intervals.md).)

For the headline regression-style summary, `coef_table` wraps the Wald entry and
adds the `z` statistic and two-sided p-value:

```julia
coef_table(fp, Y)                       # term, estimate, std_error, z, pvalue, lower, upper
coef_table(fp, Y; parm = "beta", level = 0.90)
```

Any extra keywords flow through to `confint`, so `X = X` (covariate fits) and
`N = N` (Binomial) work unchanged.

Gaussian response-column coefficients use a different table. `column_coef`
parses an IID bar, `fit_gaussian_column_coef` maximises the marginal
likelihood, and `column_coef(fit)` returns `term`, `Estimate`, `Std.Err`, and
`status`. `extract_Sigma(fit; level=:column_coef)` returns the coefficient
covariance. `phylo_coef`, `animal_coef`, `kernel_coef`, and `spatial_coef`
parse the same bars for those sources; this slice does not fit them.

```julia
term = column_coef(:(0 + x | trait))
fit = fit_gaussian_column_coef(Y, x, term; column_labels=labels)
column_coef(fit)
extract_Sigma(fit; level=:column_coef)
```

## 5. Covariates and structure

Real surveys carry site environment and species traits. GLLVModels.jl exposes several
fixed-effect front ends, all taking the same `family` marker. The `(p, n, q)`
covariate array `X` follows the engine contract `X[t, s, k]` = covariate `k` for
species `t` at site `s`:

```julia
# Shared environmental slope γ (one coefficient per covariate, all species)
fit_gllvm_cov(Y; family = Poisson(), X = X, K = 2).γ

# Species-specific slopes B (one row per species)
fit_gllvm_speciescov(Y; family = Poisson(), X = X, K = 2).B

# Community row effects ρ_s (per-site intercepts; ρ[1] ≡ 0 reference)
fit_roweffect_gllvm(Y; family = Poisson(), K = 2).ρ
```

Row effects and species-specific slopes cannot be requested in one call
(`fit_roweffect_gllvm` takes no `X`, and `fit_gllvm_speciescov` has no row effects). The
same model, which R `gllvm` fits with `row.eff = "fixed"` plus `X` and `formula = ~ x1`,
can be fitted by block-expanding the covariate array for `fit_gllvm_cov`: one slope
column per species, then one dummy column per site after the first (site 1 is the
reference, as in `fit_roweffect_gllvm`).

```julia
# Y is p x n, x is a length-n covariate
p, n = size(Y); q = p + n - 1
XX = zeros(p, n, q)
for t in 1:p, s in 1:n; XX[t, s, t] = x[s]; end              # slope of x for species t
for s in 2:n, t in 1:p; XX[t, s, p + s - 1] = 1.0; end       # row effect of site s
fit = fit_gllvm_cov(Y; family = Poisson(), X = XX, K = 1)
fit.γ[1:p]            # species-specific slopes
fit.γ[(p + 1):end]    # row effects of sites 2, ..., n
```

On a Poisson example (6 species, 40 sites, `K = 1`) this gives a log-likelihood of
-416.6651113227 and `gllvm` -416.6651113273, with the same parameter count (57). The
average of the species slopes is not separate from the row effects: the Julia and
`gllvm` slopes differ by one constant (0.3563 for all six species) with the same
log-likelihood, so compare log-likelihoods and differences between slopes, not the
slopes themselves. The fit has `p + n - 1` shared coefficients, so the number of
parameters grows with `n` and the fit takes longer as `n` grows (timed here only on the
6 species by 40 sites cell). For Poisson, Binomial, NB2, Beta, Gamma and Exponential
responses `fit_gllvm_cov` uses an exact gradient (ForwardDiff through the implicit
Newton step), falling back to a central finite difference at any point where that is
unavailable; for NB1 it uses finite differences throughout.

Row effects can instead be treated as **random** (gllvm's `row.eff = "random"`),
`ρ_s ~ N(0, σ_row²)`, which shrinks the per-site intercepts and estimates a single
row-effect SD rather than `n − 1` free intercepts:

```julia
fr = fit_row_random_gllvm(Y; family = Poisson(), K = 2)
fr.σ_row              # estimated row-effect SD
row_effects(fr, Y)    # per-site row-effect BLUPs ρ̂_s
```

The **fourth-corner** model structures the species × environment interaction
through measured traits — `Xenv` is the `n×q` site-by-covariate matrix, `TR` the
`p×r` species-by-trait matrix, and the fitted `q×r` coefficient matrix `C`
couples them (far fewer parameters than free per-species slopes):

```julia
fit_fourthcorner_gllvm(Y; family = Poisson(), Xenv = Xenv, TR = TR, K = 2).C
```

Predictor-informed latent-score means keep the latent axes random but shift
their mean by site covariates. The rotation-stable effect is the trait-scale
product `B_lv = Λ * alpha_lv'`:

```julia
fit_poisson_gllvm(Y; K = 1, X_lv = X_lv) |> extract_lv_effects
fit_ordinal_gllvm(Yo; K = 1, X_lv = X_lv) |> extract_lv_effects
```

For **constrained ordination**, the latent axes are driven by site covariates.
`fit_constrained_gllvm` (= `fit_concurrent_gllvm`, gllvm's `num.lv.c`) keeps a
residual random effect, `z_s ~ N(B' x_s, I_K)`; `fit_rrr_gllvm` (gllvm's
`num.RR`, reduced-rank regression) makes the axes a deterministic `z_s = B' x_s`
(no residual integral). Both take a 2-D `n×q` site-covariate matrix `X`:

```julia
fc = fit_constrained_gllvm(Y; family = Poisson(), X = X, K = 2)
fr = fit_rrr_gllvm(Y;         family = Poisson(), X = X, K = 2)
fr.B               # q×K constrained ordination axes (environment → latent)
fr.Λ               # p×K species loadings on those axes
getLV(fr, X)       # n×K deterministic site scores z_s = B' x_s
```

For a familiar R-`gllvmTMB`-style interface, the `@formula` front end maps a
formula plus a site-level data table onto the engine (v1: an intercept +
continuous main effects). It dispatches to `fit_gaussian_gllvm` for `Normal()`,
to `fit_gllvm_cov` for Poisson and Binomial (shared dispersion + X where the
family has one), and to the per-trait `fit_*_gllvm_grouped_cov` routes for
NB2, Beta, Gamma, and NB1 under X — **not** to `fit_gllvm_cov` for those
families. For Gamma + site covariates, prefer
`gllvm(@formula(y ~ 1 + x), …; family = Gamma())` or
`fit_gamma_gllvm_grouped_cov` rather than
`fit_gllvm_cov(Y; family = Gamma(), X = X, …)` (shared shape φ; different
log-likelihood on the same data when `p > 1`).

```julia
gllvm(@formula(y ~ 1 + temp + depth), Y, site_data; family = Poisson(), K = 2)
```

On the same `Y` and covariate design, `gllvm(@formula(y ~ 1 + …), …;
family = NegativeBinomial(), …)` and `fit_nb_gllvm_grouped_cov(Y; X = X, …)` target
the same model (log-likelihoods agree to numerical tolerance). `fit_gllvm_cov(Y;
family = NegativeBinomial(), X = X, …)` fits a **different** model (one shared `r`),
so log-likelihoods need not match even when both runs converge.

For Gaussian trait-specific variances, add `pervar=true`. This route preserves
trait intercepts in `y ~ 1 + temp`, shared site slopes, and the zero-mean choice
`y ~ 0`. `predict(fit, Y)` and `getLV(fit, Y)` then work on the training data; for
other sites pass their design as `X`. An explicit `fixed_residual_sd` can separate known residual variation
from estimated unique variance. See the executed
[per-variance examples](response-families.md#Gaussian-with-per-species-variance-—-fit_gaussian_pervar_gllvm).
For this decomposition, AGHQ requests retain exact Gaussian/Laplace and report
why unique effects are ineligible; `aghq=1` is quiet. The R bridge and intervals
remain under development.

## 6. Structured latent fields

The latent variables can themselves be given spatial or phylogenetic structure.

### Spatial SPDE fields

`fit_spde_latent_gllvm` makes the `K` latent variables **spatially smooth**
Matérn-GMRF fields over a triangular mesh (gllvm's `corLV = "spatial"`). Build a
mesh from the site coordinates with `spde_mesh_delaunay` (or `spde_mesh_grid`),
then fit with the observation locations `locs` (`M×2`):

```julia
nodes, tris = spde_mesh_delaunay(locs)          # mesh from site coordinates
fs = fit_spde_latent_gllvm(Y, nodes, tris, locs; family = Poisson(), K = 1)
fs.κ, fs.τ                                       # fitted Matérn range / precision params
```

The default start follows the size of the domain, so the coordinates can be in any unit.
`κ` and `τ` are reported in that unit: with coordinates multiplied by `s`, the same fit has
`κ / s` and `τ * s`.

`spatial_latent` is the R `spatial_latent(0 + trait | coords, d = K)` name for that
fit. It calls `fit_spde_latent_gllvm` with `K = d`. Pass the mesh as `nodes`
and `tris` (the same arguments as the fitter). `unique = true` and `rho != 1`
are refused in this slice. The rank is `d`, matching R; do not pass `K`.
A quoted term is accepted as the first argument:

```julia
fit = spatial_latent(:(spatial_latent(0 + trait | coords, d = 1)),
                     Y, nodes, tris, locs; family = Normal())
```

`spatial_dep(0 + trait | coords)` is that same fit at full rank (`K` equal to the
number of traits). `spatial_indep` fits independent per-trait Matérn fields with
a shared range, summing [`spde_gaussian_marginal_loglik`](@ref); pass
`common = true`, or call `spatial_scalar`, when every trait shares one precision
scale. Both are Gaussian. `rho` other than 1 is refused.

```julia
spatial_indep(:(spatial_indep(0 + trait | coords)), Y, nodes, tris, locs)
spatial_dep(:(spatial_dep(0 + trait | coords)), Y, nodes, tris, locs; family = Normal())
```

The headline capability is **kriging** to new, unobserved locations:
`predict_spatial` finds the field mode from the training data, then interpolates
the fitted Matérn field to `new_locs`:

```julia
μ_new = predict_spatial(fs, Y, locs, new_locs; type = :response)   # p×M′
```

#### [REML for spatial fields](@id reml-spatial)

Maximum likelihood (ML) is the default. `reml = true` asks for restricted maximum likelihood
(REML), which allows for the trait means that were estimated. It is experimental and Gaussian only.

It works in [`fit_spde_gaussian`](@ref) (one trait), [`spatial_indep`](@ref),
[`spatial_scalar`](@ref), [`fit_spde_latent_gllvm`](@ref), [`spatial_latent`](@ref) and
[`spatial_dep`](@ref). The last three need `family = Normal()`, from Distributions. `algorithm` is `:ai_reml` (the
default) or `:lbfgs`. The result is a [`GaussianREMLTermsFit`](@ref) with `model = :spatial`.

Here three traits are measured at 100 sites. Each trait has its own smooth spatial field.

```@example reml_spatial
using GLLVModels, LinearAlgebra, Random
rng = Xoshiro(2172)
locs = 10 .* rand(rng, 100, 2)                       # site coordinates, in km
nodes, tris = spde_mesh_grid(locs; nx = 12, ny = 12)
Cdiag, G = spde_fem(nodes, tris)
A = spde_projector(nodes, tris, locs)
κ = 1.0                                              # true range parameter, per km
Q = spde_precision(Cdiag, G, κ, 1 / (sqrt(4π) * κ))  # field variance about 1
field = A * (cholesky(Symmetric(Matrix(Q))).U \ randn(rng, size(nodes, 1), 3))
Y = [1.0, 2.0, 0.5] .+ field' .+ 0.5 .* randn(rng, 3, 100)   # traits × sites

fit = spatial_indep(Y, nodes, tris, locs; reml = true)
κhat = fit.relation.value
Σ = extract_Sigma(fit; level = :spatial).Sigma
println("status:             ", fit.status)
println("range parameter κ:  ", round(κhat; digits = 2), " (SE ", round(fit.relation.se; digits = 2), ")")
println("range in km:        ", round(sqrt(8) / κhat; digits = 2))
println("field variances:    ", round.(diag(Σ) ./ (4π * κhat^2); digits = 2))
println("residual SD:        ", round(fit.sigma_eps; digits = 2))
println("trait means and 95% intervals:")
show(stdout, "text/plain", round.([coef(fit) confint(fit)]; digits = 2))
```

**What `Sigma` means.** `extract_Sigma(fit; level = :spatial).Sigma` is the covariance between
traits for the field with `τ = 1`. It is not the variance of the field, and it can be much larger.
For the default `α = 2`, the variance of the field away from the mesh edge is `Sigma / (4π κ²)`,
as in the example. The distance at which the correlation has fallen to about 0.1 is
`sqrt(8) / κ`. `fit.relation` holds `κ`, its standard error, and `tau`. With a variance per trait,
`tau[t] = 1 / sqrt(Sigma[t, t])`. With loadings (`spatial_latent`, `spatial_dep`), `tau` is 1 and
the loadings carry the scale. The standard errors in `fit.se_Σ` are for `Sigma`, not for
`Sigma / (4π κ²)`.

**Check `fit.status` first.**

| `status` | Meaning | What to do |
|---|---|---|
| `:interior` | An ordinary maximum. | Use the fit. |
| `:boundary` | A variance is zero, or the range is at a limit of the search. `fit.boundary` names it. | Estimates can be used. See below for the range. |
| `:flat` | The data do not determine the range. | Do not use the range or the covariances that go with it. |
| `:no_maximum` | The likelihood keeps rising, or the residual SD is too small to compute. | Do not use the estimates. |
| `:failed` | The search did not finish. | Do not use the estimates. |

`fit.converged` is `true` only for `:interior`. If every spatial variance is zero, the range is
not defined and `fit.relation.value` is `NaN`.

The range can end at a limit. `κ` is searched from 0.1 divided by the size of the mesh to 100
divided by its shortest edge. At a lower limit the field is almost flat over the whole area. At an
upper limit the field changes between neighbouring mesh nodes. `"range"` is then in
`fit.boundary`, `κ` is that limit and has no standard error. The other standard errors hold it there.

An `:interior` fit can also have no limit on one side. The fit then warns: the restricted
likelihood at that end of the search is within 0.5 of the best value, which is the drop that gives
one standard error. The estimate stands and `fit.converged` is `true`, but do not trust the
standard error of the range.

**Comparing fits.** [`aic`](@ref) and [`bic`](@ref) of REML fits warn. Compare them only between
REML fits with the same mean model and the same observed cells.

**Speed.** REML uses a full site by site matrix, where ML uses the sparse mesh. In one test with 1,000 sites, REML took
about 6 seconds and ML about 0.1. More sites than that have not been tried.

**Missing values.** REML allows them: give them as `missing`, or use `mask`. Fits with missing cells are slower,
because a shortcut for complete data cannot be used.

**What REML refuses.** [`predict_spatial`](@ref), [`getLV`](@ref), [`confint_spde_latent`](@ref),
`coef_table`, and the other prediction, simulation and interval functions written for ML fits stop
with an `ArgumentError`. So do the ML search settings, such as `g_tol` and `κ_init`.
`coef`, `vcov`, `stderror`, `confint` and `extract_Sigma` work.

### Phylogenetic GLLVM

`fit_phylo_glm` fits a per-species phylogenetic random intercept correlated
across species by a tree, via an augmented-state joint Laplace over the sparse
phylogenetic precision. Build the augmented tree from a Newick string with
`augmented_phy` (its leaf order must match the rows of `Y`, and
`p == phy.n_leaves`):

```julia
phy = augmented_phy("((A:0.1,B:0.2):0.3,C:0.5);")   # p = phy.n_leaves
fph = fit_phylo_glm(Y, phy; family = Poisson())      # Y is p×n
fph.σ²_phy                                            # estimated phylogenetic variance
```

`family` accepts the usual markers (`Poisson()`, `NegativeBinomial()`,
`Binomial()`, …); supply `N` for Binomial. As `σ²_phy → 0` the fit reduces to the
independent-family marginal. When the variance ends at zero, the
estimates are kept, but `fph.converged` is `false` and `fph.convergence.status`
is `:boundary`. That is common in this model, because each species also has its
own intercept.

Each species also has its own free intercept, and the phylogenetic intercept is
one value per species shared across sites, so the two add and the data cannot
separate them: in this layout `σ²_phy` is not identified and is usually estimated
at or near zero. gllvmTMB does the same when every species has a free intercept;
its usual layout (intercepts per trait shared across species, with replicated
species-by-trait cells) does identify the variance, and this route has no
equivalent mode yet.

#### R-convention precision (`PrecisionPhy`) and the `correlation` estimand

`AugmentedPhy` (from `augmented_phy`/`make_phy`) is the native-Julia
representation: leaves-first (`make_phy` keeps the node numbers of its edge
list), root included, raw branch lengths — the
convention `σ²_phy` fits under by default. R's `gllvmTMB` twin instead ships a
**precision** already reduced to one canonical form (root dropped,
internal-first/tips-last, unit root-to-tip height baked in) — the shape
`animal_*`/pedigree/kernel inputs arrive in on the R side, and what a future
bridge slice will hand across for phylo/animal parity fits.
`PrecisionPhy(phy::AugmentedPhy)` builds that R-convention bundle from a
native tree without any inversion (only a row/col drop and a permutation),
and feeds the identical `gaussian_marginal_loglik_sparse_phy` kernel as
`AugmentedPhy` itself:

```julia
phy = augmented_phy("((A:0.1,B:0.2):0.3,C:0.5);")
pp  = PrecisionPhy(phy)                 # correlation = false: same estimand as phy
recomputed, shipped, abs_diff = precision_logdet_check(pp)   # per-fit log-det checksum
```

Passing `correlation = true` — to `augmented_phy`, `make_phy`, or
`PrecisionPhy` — rescales the precision to **unit root-to-tip height** (R's
fit-path convention: `σ²_phy` then absorbs the raw tree scale). It requires
an ultrametric tree (root-to-tip heights equal within `sqrt(eps())`); a
non-ultrametric tree raises `GJL-GATE-PHYLO-NONULTRAMETRIC` rather than
silently fitting an estimand that has no R fit to pair against. `σ²_phy`
fitted with `correlation = true` is exactly `height` times the `σ²_phy`
fitted with `correlation = false`, for the same actual model — the two give
**identical log-likelihoods**, only the variance parameterisation differs.
Native Julia fits default to `correlation = false` (opt-in — a default flip
would silently change every existing user's `σ²_phy` by a tree-dependent
factor). This keeps established Julia estimates on the same scale while making
the R-compatible convention an explicit choice.

#### Fitting R's `phylo_latent()` model: `fit_phylo_latent_gllvm`

`fit_phylo_latent_gllvm` is the named twin of gllvmTMB's bare Gaussian
`phylo_latent(species, d = K)`. It always uses the unit-height convention (R's
fit path), matches species to tips **by label**, and returns a
`PrecisionMultivariateFit` with one shared residual variance:

```julia
tree = "(((s1:2,s2:2):1,(s3:1,s4:1):2):1,((s5:1.5,s6:1.5):1,(s7:1,s8:1):1.5):1.5);"
species = repeat(["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8"]; inner = 2)
Y = randn(3, length(species))            # traits x observations
fit = fit_phylo_latent_gllvm(Y, species; d = 1, tree = tree)
extract_Sigma(fit; level = :phy, part = :shared).Sigma   # Lambda * Lambda'
extract_phylo_signal(fit)                # H2 = 1 per trait for this bare model
```

A labelled dense covariance works too (`vcv = C, tip_labels = labels`, or its
alias `A = C`); as in R, a `1e-8` ridge is added before inversion, so the tree
and dense routes agree to about `1e-5` in log-density. Polytomies in a Newick
tree are admitted as R admits them. Report `Sigma_phy = Lambda * Lambda'`:
the loadings themselves are fixed only up to rotation and sign of their
columns. `Ainv = P` (with `tip_labels`) is inverted first and then follows the dense
route, as R's keyword does. `rho != 1` is refused by a labelled scope fence for
now. `reml = true` (experimental) gives restricted maximum likelihood instead; see
[REML with a tree or pedigree](@ref reml-tree).

## 7. Choosing a family

Match the family to the response support and its mean–variance behaviour:

- **Counts.** Start with `Poisson()`. If the data are overdispersed (variance
  grows faster than the mean), move to `NegativeBinomial()` — NB2
  (`fit_nb_gllvm`, `Var = μ + μ²/r`) for quadratic overdispersion, NB1
  (`fit_nb1_gllvm`, `Var = μ(1+φ)`) when it grows linearly.
- **Excess zeros.** If zeros are more common than the count family predicts,
  use a zero-inflated model (`fit_zip_gllvm`, `fit_zinb_gllvm`) for a structural-
  zero mixture, or a hurdle model (`fit_hurdle_poisson_gllvm`,
  `fit_hurdle_nb_gllvm`) when presence and abundance are governed by distinct
  processes.
- **Presence/absence and trials.** `Binomial()` (with `N` trials; `N ≡ 1` is
  Bernoulli for presence/absence).
- **Proportions in (0,1).** `Beta()`. If there are point masses at 0 (or at 0 and
  1), use `fit_gllvm(Y; family = BetaHurdle())` (zero) or
  `fit_gllvm(Y; family = OrderedBeta())` (zeros and ones).
- **Positive continuous (biomass, size).** `Gamma()` (or `Exponential()` with no
  dispersion). With exact zeros mixed in, use a delta model
  (`fit_delta_gamma_gllvm`, `fit_delta_lognormal_gllvm`) or `fit_tweedie_gllvm`
  (which estimates the power `p` and handles the zeros in one model).
- **Ordered categories.** `Ordinal()` (proportional-odds cumulative logit).

When a Laplace fit looks unstable (a degenerate Hessian, implausible dispersion),
the variational (`fit_*_gllvm_va`) drivers optimise an ELBO instead — slower but
steadier; see [Response families](response-families.md). A `missing` cell is
handled as on the Laplace fitters: the observation mask is derived, the cell is
dropped from the ELBO, and the fitter reports that once. The value these fits report is
the ELBO, a lower bound on the log-likelihood: the display labels it, and `aic` and `bic`
warn on it. Use Laplace fits to compare models.

The variational drivers use a Gaussian posterior with a **diagonal** covariance for
each site, `q(z_s) = N(m_s, diag(v_s))`. R `gllvm`'s default is a full covariance per
site (`control.va = list(Lambda.struc = "unstructured")`). With `K = 1` the two are the
same model. With `K ≥ 2` a Julia VA fit matches `gllvm(...; method = "VA")` only when
`gllvm` is given `control.va = list(Lambda.struc = "diagonal")`. In one Poisson example
(8 species, 150 sites, `K = 2`) the Julia VA objective is -2364.223 and so is `gllvm`'s with
`"diagonal"`, while `gllvm`'s default gives -2345.541 and loadings close to the Laplace fit
(`ΛΛᵀ` within 1 percent), where the Julia VA loadings are 33 percent away.

See also: [Get started](quickstart.md) · [Working with a fit](working-with-a-fit.md) ·
[Response families](response-families.md) · [Structured dependence](structured-dependence.md) ·
[Confidence intervals](confidence-intervals.md) · [Reference](api.md).
