# Temporal covariance source

GLLVModels.jl fits one temporal covariance source for repeated
measurements of several responses on each series (an individual, a site, a
population) at ordered occasions. It is the Julia counterpart of gllvmTMB's
`temporal_indep()`, `temporal_dep()` and `temporal_latent()`, for the temporal
source by itself or beside ordinary `unit` / `unit_obs` terms.

## The model

With one row per series, occasion and response (and optionally replicate),

```math
y \sim N\bigl(X\beta,\; Z\,(K \otimes \Sigma_T)\,Z^\top + \sigma_\varepsilon^2 I\bigr).
```

``K`` is block diagonal over series. Within a series it is ``\phi^{|t-u|}``
for AR1 (`structure = :ar1`, integer-valued occasions, gaps kept) or
``\exp(-\kappa |t-u|)`` for OU (`structure = :ou`, elapsed numeric time). The
trait block ``\Sigma_T`` depends on the constructor:

| Constructor | ``\Sigma_T`` |
| --- | --- |
| `temporal_indep` | ``\operatorname{diag}(\psi_1, \dots, \psi_p)`` |
| `temporal_dep` | ``L L^\top``, lower-triangular ``p \times p`` factor |
| `temporal_latent` | ``\lambda \lambda^\top`` (rank one) |
| `temporal_latent(...; unique = true)` | ``\lambda \lambda^\top + \operatorname{diag}(\psi)`` |

With `unique = true` the diagonal part follows the same AR1 or OU process
across occasions; it is not independent occasion noise. ``\phi = (1 -
10^{-6}) \tanh\theta`` and ``\kappa = e^\theta``. The likelihood is exact (no
Laplace approximation). At least three traits and three occasions per series
are required, as in gllvmTMB.

## Fitting

Download the Gaussian [AR1 latent panel](assets/temporal-ar1-latent.tsv)
and [OU dependent panel](assets/temporal-ou-dependent.tsv). Each panel has
three responses measured at 12 occasions in 40 series. The examples fit
each model twice. Long data use `value` for the measurement and `response`
for its label. Wide data put the three measurements in separate columns.
Here `series` is the unit identifier in both layouts.

### Julia

```julia
using DelimitedFiles, GLLVModels

function temporal_example(file; latent)
    cells, _ = readdlm(file, '\t', Any; header = true)
    data = (series = String.(cells[:, 1]), occasion = Float64.(cells[:, 2]),
            response = String.(cells[:, 3]), value = Float64.(cells[:, 4]))
    term(bar) = latent ? temporal_latent(bar; time = :occasion, d = 1, unique = true) :
                         temporal_dep(bar; time = :occasion, structure = :ou)
    long_fit = gllvm(@formula(value ~ 0 + response), data;
        response = :response, unit = :series, temporal = term(:(0 + response | series)))

    first_response = data.response .== "t1"
    wide = (series = data.series[first_response], occasion = data.occasion[first_response],
            t1 = data.value[first_response], t2 = data.value[data.response .== "t2"],
            t3 = data.value[data.response .== "t3"])
    wide_fit = gllvm(:(responses(t1, t2, t3) ~ 1), wide;
        unit = :series, temporal = term(:(1 | series)))
    @assert nobs(long_fit) == nobs(wide_fit) == 1440
    @assert isapprox(loglikelihood(long_fit), loglikelihood(wide_fit); atol = 1e-6)
    return (loglikelihood(long_fit), extract_temporal(long_fit).time.value)
end

ar1 = temporal_example("temporal-ar1-latent.tsv"; latent = true)
ou = temporal_example("temporal-ou-dependent.tsv"; latent = false)
```

### R

```r
library(gllvmTMB)

temporal_example <- function(file, latent) {
  data <- read.delim(file)
  wide <- reshape(data, idvar = c("series", "occasion"),
                  timevar = "response", direction = "wide")
  names(wide) <- sub("^value[.]", "", names(wide))
  if (latent) {
    long_formula <- value ~ 0 + response +
      temporal_latent(0 + response | series, time = occasion, d = 1, unique = TRUE)
    wide_formula <- responses(t1, t2, t3) ~ 1 +
      temporal_latent(1 | series, time = occasion, d = 1, unique = TRUE)
  } else {
    long_formula <- value ~ 0 + response +
      temporal_dep(0 + response | series, time = occasion, structure = "ou")
    wide_formula <- responses(t1, t2, t3) ~ 1 +
      temporal_dep(1 | series, time = occasion, structure = "ou")
  }
  control <- gllvmTMBcontrol(n_init = 1L, se = FALSE, optimizer = "optim",
    optArgs = list(method = "BFGS", control = list(reltol = 1e-15, maxit = 5000)),
    optimizer_passes = 3L)
  long_fit <- gllvmTMB(long_formula, data, response = "response", unit = "series",
                       family = gaussian(), control = control, silent = TRUE)
  wide_fit <- gllvmTMB(wide_formula, wide, unit = "series",
                       family = gaussian(), control = control, silent = TRUE)
  stopifnot(nobs(long_fit) == 1440L, nobs(wide_fit) == 1440L,
            abs(as.numeric(logLik(long_fit) - logLik(wide_fit))) < 1e-6)
  c(as.numeric(logLik(long_fit)), extract_temporal(long_fit)$time$value)
}

ar1 <- temporal_example("temporal-ar1-latent.tsv", latent = TRUE)
ou <- temporal_example("temporal-ou-dependent.tsv", latent = FALSE)
```

The example likelihoods are about −1502.58 for AR1 and −1731.59 for OU.
The AR1 persistence is about 0.576 and the OU decay rate is about 0.676.
To stack a different panel, match its rows by series, occasion and replicate
where applicable. The supplied files have the same row order within each
response. The wide Julia entry covers the standalone Gaussian model with
one fixed intercept per response. Use a different name for any metadata
column that would take the output label name `response`. Use the long entry
when adding ordinary
unit terms or fixed covariates.

The supplied panels have complete measurements. Where a panel has
replicates, name the replicate column in the temporal term. Missing
measurements, incomplete response panels, and non-integer AR1 times raise a
[`TemporalContractError`](@ref).

In an unreplicated `temporal_indep` fit, the temporal variances and the
residual variance are separated only by the temporal correlation. With little
persistence the fit can put all variation in one of them.

A variance can sit on its zero boundary: a fit can return `theta_temporal_diag`
near -180 (so `psi` is numerically zero) and still report `converged = true`.
Read `fit.psi` or [`extract_temporal`](@ref), not the raw coordinates. With
`temporal_latent(...; unique = true)` the likelihood can also have more than
one local optimum.

Julia sorts the response labels. gllvmTMB uses the factor
levels of the response column, so an R analysis with custom factor levels shows the
`psi` and loading rows in a different order; the likelihood and every fitted
covariance are the same up to that permutation.

For a long fit, use `update(fit; data = revised_panel)` to refit the saved model with a
replacement panel. Add `evaluate = false` to see the saved Julia call with
those inputs without starting the fit.

## Beside ordinary unit and unit_obs terms

Ordinary covariance terms go in the `structure` argument as quoted
expressions, as in gllvmTMB:

```julia
# `data` is a long table as above that also has a `unit_obs` column.
fit = gllvm(@formula(value ~ 0 + response), data;
    temporal = temporal_indep(:(0 + response | series), :occasion),
    response = :response, unit = :series, unit_obs = :unit_obs,
    structure = [:(latent(0 + response | series, d = 1)), :(indep(0 + response | unit_obs))])
```

| Term | Covariance added to ``V`` | Coordinates |
| --- | --- | --- |
| `indep(0 + trait \| g)` | ``J_g \circ \operatorname{diag}(\psi_g)`` | `theta_diag_B` / `theta_diag_W` |
| `dep(0 + trait \| g)` | ``J_g \circ L_g L_g^\top`` | `theta_rr_B` / `theta_rr_W` |
| `latent(0 + trait \| g, d = 1)` | ``J_g \circ (\Lambda_g \Lambda_g^\top + \operatorname{diag}(\psi_g))`` | both (`unique = false` drops the diagonal) |
| `(1 \| g)` | ``\sigma_{re}^2 J_g`` (shared by all traits) | `log_sigma_re_int` |

``J_g`` is one when two rows share a level of `g`. `g` must be the `unit`
column (the stable unit tier, reported as `Sigma_B`) or the `unit_obs` column
(the within-unit tier, `Sigma_W`); `unit` defaults to the temporal series
column. As in gllvmTMB, `unit_obs` must be nested in `unit`, and a stable unit
term needs `series` and `unit` to index the same entities (the labels may
differ). One ordinary term per level is admitted here. The parameter vector
follows gllvmTMB's measured `opt$par` order: `b_fix`, `log_sigma_eps`,
`theta_rr_B`, `theta_temporal_time`, `theta_temporal_rr`,
`theta_temporal_diag`, `theta_diag_B`, `theta_rr_W`, `theta_diag_W`,
`log_sigma_re_int`.

The residual SD follows gllvmTMB's suppression rule. When a unit or unit_obs
diagonal term is at the per-row level (each trait and level has one row) and
the workflow is replicated, ``\sigma_\varepsilon`` is fixed at
``\max(10^{-3}\,\mathrm{sd}(y), 10^{-6})``, the fit prints a note, and
`log_sigma_eps` leaves the parameter vector, so `dof` and AIC count one
coordinate fewer. An unreplicated temporal fit keeps ``\sigma_\varepsilon``
free even then; the per-row variance and the residual are then separated only
by the model structure.

[`extract_ordination`](@ref) with `level = :unit` returns the conditional unit
scores of a `latent` or `dep` unit term, one row per unit (for a rank-one
`temporal_latent` fit without one, the temporal state scores).
Use `component = :total` (or `"total"`) to request those same scores explicitly.
For ordinary `unit` or `unit_obs` loadings, `component = :innovation` also gives
the total scores, and `component = :mean` gives zero scores. Reconstructed
temporal states are available only as `:total`.
`simulate(fit; condition_on_RE = false)` redraws every ordinary tier as well
as the temporal states, and [`update`](@ref) refits with named overrides.

## Helper routes

| Function | What it returns | Scope |
| --- | --- | --- |
| [`forecast_temporal`](@ref) | conditional forecast and predictive SD at future occasions of fitted series | unreplicated `temporal_indep` |
| [`profile_temporal`](@ref) | likelihood profile bounds for ``\phi`` or ``\kappa`` | unreplicated `temporal_indep` |
| [`bootstrap_temporal`](@ref) | parametric bootstrap refits of ``\phi`` or ``\kappa``, failures kept | unreplicated `temporal_indep` |
| [`compare_temporal`](@ref) | AIC table, no likelihood-ratio test | every mode, structure and workflow |

The first four refuse a fit with an ordinary term, naming its tiers as
gllvmTMB does (`diag_B`, `rr_B`, `diag_W`, `rr_W`, `re_int`); gllvmTMB has no
contract for them yet. None of these is a calibrated interval: the forecast SD ignores parameter
uncertainty, and the profile and bootstrap describe the fitted-parameter
likelihood only. `predict(fit)` returns the in-sample fitted predictor and
`simulate(fit; condition_on_RE)` draws new responses. `confint`,
`bootstrap_ci` and `ordination_uncertainty` refuse temporal fits, because
their algorithms assume independent latent scores.

## Bootstrap with matched seeds

Use a standalone Gaussian `temporal_indep` fit with no replicates.
Here `panel` has columns `series`, `occasion`, `response` and `value`,
with integer occasions for the AR1 model.

```r
fit <- gllvmTMB(
  value ~ 0 + response +
    temporal_indep(0 + response | series, time = occasion, structure = "ar1"),
  data = panel, unit = "series", response = "response",
  control = gllvmTMBcontrol(se = FALSE)
)
draws <- bootstrap_temporal(fit, n_boot = 3L, seed = 260931L)
```

```julia
fit = gllvm(
    @formula(value ~ 0 + response), panel; unit = :series, response = :response,
    temporal = temporal_indep(:(0 + response | series), :occasion),
)
draws = bootstrap_temporal(fit; n_boot = 3, seed = 260931, rule = :gllvmtmb)
```

Both calls use replicate seeds 560641, 1302267164 and 1709810938.
The reported `time_estimate` is persistence for AR1. For OU, use
`structure = "ou"` in R or `:ou` in Julia and supply the elapsed
time column; the same field reports the fitted decay rate.

The Julia rule uses R's seed sampling and normal innovations, then refits
each draw in Julia. Small differences in each engine's fitted parameters
can change the simulated response and refit estimates. Inspect
`convergence` and `error` before summarizing the rows. Remove the rule
to use Julia's native stream. The three-replicate example checks the
interface and seed sequence.

## Not available yet

More than one ordinary term per level and `common = true`, the
cross-source cells (a temporal source paired with a kernel, phylogenetic,
animal or spatial source), wide models with extra fixed or ordinary covariance
terms, offsets, new-data prediction for dependent or latent terms, and the R
bridge.
Function signatures are in the [API reference](api.md#Temporal-Covariance-Source).
