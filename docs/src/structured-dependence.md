# Structured dependence: phylogenetic, animal-model, and spatial

This page covers two Gaussian covariance models that are easy to confuse. Pick
the axis on which the covariance is defined before choosing a fitter.

| Covariance is among | Response layout and guide |
|---|---|
| Response rows | `Y`: entities × occasions; [row model](#row-structured-model) |
| Source groups | `Y`: traits × units; [source model](#fixed-source-groups) |

Use `fit_gaussian_gllvm` for the row model and `fit_gaussian_sources` for the
source-group model. In the latter, a projection maps source groups to the
observed units in the columns of `Y`.

The first model accepts any p × p positive-definite covariance through
`Σ_phy`; phylogenetic, animal-model, and spatial examples differ only in where
that row covariance comes from. The fixed-source model uses one or more known
source-node covariances projected onto observed units. Transposing `Y`, a
covariance matrix, or a similarly named argument does not make the models
equivalent.

## [The common model](@id row-structured-model)

Let `y` be a p × n matrix of continuous traits (or outcomes) measured on
`p` entities (species, individuals, sites) at `n` occasions (sites, visits).
The Gaussian GLLVM with a structured random effect is:

```
y[:, s] = Λ_B η_s + u + ε[:, s]
```

where:

- `Λ_B` (p × K) are the unit-tier loadings estimated freely,
- `η_s ~ N(0, I_K)` are independent site-level latent variables,
- `Λ_phy` (p × K_phy) and/or per-trait signed scales `σ_phy` (length p) capture structured dependence,
- `u ~ MVN(0, B)` is drawn once and shared across all columns,
- `ε[t, s] ~ N(0, σ²_eps)` is the residual.

The marginal covariance of `vec(y)` is `I_n ⊗ A + J_n ⊗ B` where

- `A = Λ_B Λ_B' + σ²_eps I_p` (site covariance),
- `B = (Λ_phy_aug Λ_phy_aug') .* Σ_phy` (structured between-site block).

Here `vec(y)` stacks the columns: all entities at the first occasion,
then all entities at the next. `J_n` is the all-ones matrix, and
`Λ_phy_aug` combines the structured loading columns with `σ_phy` when
present. A single occasion has covariance `A + B`; two different occasions
have cross-covariance `B` because they share the same `u`. The full
covariance is therefore not block-diagonal across occasions when `B` is
nonzero. `sigma_y_site(fit)` returns only `A`, including residual noise.

Two p × p Cholesky factorisations handle this regardless of `n`.

> **Dense path only.** The fast O(p) sparse path (`likelihood_sparse_phy.jl`,
> `sparse_phy.jl`) exploits tree structure and is not applicable here. The
> standard dense Gaussian path is used for all three cases below.

---

## 1. Phylogenetic (tree covariance)

Build `Σ_phy` from a phylogenetic tree using `PhyloNetworks`, `Phylo`, or any
package that returns a variance-covariance matrix on the tips.

The block below is self-contained: `Σ_phy` is written out for the four-tip tree
`((a:1,b:1):1,(c:1,d:1):1);` (covariance = shared root-to-ancestor path length).
For a real tree, replace it with the `vcv` of the tree object from
`PhyloNetworks` (not a GLLVModels.jl dependency; install separately).

```julia
using GLLVModels, Random
Random.seed!(1)

Σ_phy   = [2.0 1.0 0.0 0.0;
           1.0 2.0 0.0 0.0;
           0.0 0.0 2.0 1.0;
           0.0 0.0 1.0 2.0]    # p × p tip covariance, p = 4
y       = randn(4, 40)         # p × n trait matrix (illustrative noise)

fit = fit_gaussian_gllvm(y;
    K              = 2,
    has_phy_unique = true,
    Σ_phy          = Σ_phy)
```

The tree-tip ordering must match the rows of `y`. This specifies a particular
row-structured Gaussian model; a tree covariance alone does not establish
equivalence to a multivariate phylogenetic model with separate grouping levels.

### [Gaussian phylogenetic intercept and slope](@id paired-phylo-random-slope)

The [measurements](assets/phylo-random-slope.csv) contain 720 observed
values across three responses and 30 units. The [tree](assets/phylo-random-slope.newick)
names those units at its tips. The predictor `x` can vary within a unit and
between responses, so this example fits the measured long rows directly.
The intercept and slope each have their own rank-one cross-response
covariance, with zero covariance between the two fields.

**R**

```r
library(gllvmTMB)

data <- read.csv("phylo-random-slope.csv")
tree <- ape::read.tree("phylo-random-slope.newick")
fit <- gllvmTMB(
  value ~ 0 + response + phylo_latent(1 + x | unit, d = 1, tree = tree),
  data = data, response = "response", unit = "unit", cluster = "unit",
  control = gllvmTMBcontrol(se = FALSE)
)
stopifnot(nobs(fit) == 720L)
sigma <- extract_Sigma(fit, level = "phy_slope")
print(sigma)
```

**Julia**

```julia
using GLLVModels, DelimitedFiles

rows, _ = readdlm("phylo-random-slope.csv", ',', Any; header = true)
data = (; value = Float64.(rows[:, 1]), response = String.(rows[:, 2]),
          unit = String.(rows[:, 3]), x = Float64.(rows[:, 4]))
tree = strip(read("phylo-random-slope.newick", String))
fit = gllvm(
    :(value ~ 0 + response + phylo_latent(1 + x | unit, d = 1, tree = tree)), data;
    response = :response, unit = :unit, cluster = :unit,
    kernel_env = (; tree), se = false,
)
@assert nobs(fit) == 720
sigma = extract_Sigma(fit; level = :phy_slope)
show(stdout, MIME"text/plain"(), sigma)
```

Both fits display separate named covariance matrices for the intercept and
slope. The Julia example uses complete, unweighted Gaussian data and ML
with `se = false`. It requires slope predictors that vary within each
response enough to distinguish the projected intercept and slope kernels.

---

## 2. Animal model (pedigree / genomic relatedness)

The animal model (Henderson 1984) uses a relatedness or genomic relationship
matrix (GRM / NRM) as `Σ_phy`. Build the dense numerator relationship matrix
from a three-column pedigree (`id`, `sire`, `dam`) with [`pedigree_to_A`](@ref),
or compute a genomic relationship matrix with an external marker tool (for
example `rrBLUP`, PLINK `--make-grm`, or `AGHmatrix`).
[`pedigree_to_Ainv_sparse`](@ref) returns the sparse Henderson/Quaas inverse.
Both constructors are experimental. Pass the dense matrix through
`relatedness_cov` before fitting.

```julia
using GLLVModels

# A is a precomputed p × p relatedness / GRM matrix (from your pedigree tool);
# here a toy 4 × 4 matrix with two full-sib pairs. `y` is the matrix from section 1.
A      = [1.0 0.5 0.0 0.0;
          0.5 1.0 0.0 0.0;
          0.0 0.0 1.0 0.5;
          0.0 0.0 0.5 1.0]
Σ_rel  = relatedness_cov(A)           # symmetrize + small jitter for SPD

fit = fit_gaussian_gllvm(y;
    K              = 2,
    has_phy_unique = true,
    Σ_phy          = Σ_rel)
```

`relatedness_cov` validates a precomputed relatedness matrix. A pedigree table
goes through [`pedigree_to_A`](@ref) first; marker genotypes stay with an
external GRM tool.

### Retrieving the structured variance fraction

After fitting, the per-trait phylogenetic signal (fraction of variance explained
by the structured effect) is available via `phylo_signal`:

```julia
fraction = phylo_signal(fit; Σ_phy = Σ_rel)   # length-p vector
```

Supply the covariance used for fitting: without it, `phylo_signal` assumes
a unit diagonal. The fraction is `B[t,t] / (A[t,t] + B[t,t])`, so its
denominator includes the residual noise as well as the structured variance.

Interpreting this quantity as heritability requires a compatible genetic design
and variance decomposition; a relatedness matrix alone does not establish that.

---

## 3. Spatial dependence (coordinates)

Build `Σ_phy` from p × d location coordinates using `spatial_cov`. Three
kernel families are supported:

| Kernel        | Formula                                     | Notes                        |
|---------------|---------------------------------------------|------------------------------|
| `:exponential`| `sill * exp(-d / range)`                    | Matérn ν = 0.5               |
| `:gaussian`   | `sill * exp(-(d / range)²)`                 | Over-smooth, use with care   |
| `:matern`     | Matérn with smoothness ν (default ν = 1.5)  | ν = 0.5 → exponential (verified) |

```julia
using GLLVModels

# coords is a p × 2 (or p × d) matrix of spatial coordinates; `y` is from section 1
coords  = [0.0 0.0; 50.0 0.0; 0.0 50.0; 50.0 50.0]
Σ_sp    = spatial_cov(coords;
              kernel     = :matern,
              range      = 100.0,   # in coordinate units
              smoothness = 1.5,
              sill       = 1.0,
              nugget     = 1e-6)

fit = fit_gaussian_gllvm(y;
    K              = 2,
    has_phy_unique = true,
    Σ_phy          = Σ_sp)
```

A non-zero `nugget` is added to the diagonal and is required for
positive-definiteness when two locations are identical or very close.

---

## Spatial fields on a supplied mesh

This standalone Gaussian model measures three responses at each of 16
units. A spatial field links nearby units, and one latent loading per
response describes their shared spatial variation. The fit estimates
the inverse range and observation variance. Both languages use the same
[observations](assets/spatial-panel.csv), [mesh nodes](assets/spatial-nodes.csv)
and [triangles](assets/spatial-triangles.csv).

Use `spatial(1 | unit, mesh = mesh)` for independent fields that share one
spatial variance and range. This is the scalar mode in both data layouts.
With `0 + response` before the bar, name the mode explicitly. Use `indep`
for separate response variances, `dep` for a full response covariance, or
`latent` for a reduced-rank covariance. In Julia, mode can be a symbol or
a string. The mesh supplies the coordinates for the fitted units.

For the latent mode, `unique = true` adds one independent spatial field per
response alongside the shared latent fields. All fields use the same mesh
and range. The observation variance still describes independent noise.

### Julia

```julia
using DelimitedFiles, GLLVModels
read_asset(name, T) = first(readdlm(name, ',', T; header = true))
panel = read_asset("spatial-panel.csv", Any)
nodes = read_asset("spatial-nodes.csv", Float64)
triangles = read_asset("spatial-triangles.csv", Int)
units = String.(panel[:, 1])
wide = (unit = units, t1 = Float64.(panel[:, 4]),
        t2 = Float64.(panel[:, 5]), t3 = Float64.(panel[:, 6]))
locations = (unit = units, x = Float64.(panel[:, 2]), y = Float64.(panel[:, 3]))
mesh = make_mesh(locations, [:x, :y]; mesh = (nodes, triangles), id_col = :unit)
long = (unit = repeat(units; inner = 3),
        response = repeat(["t1", "t2", "t3"]; outer = length(units)),
        value = vec(hcat(wide.t1, wide.t2, wide.t3)'))

wide_fit = gllvm(:(responses(t1, t2, t3) ~ 1 +
    spatial_latent(1 | coords, mesh = mesh, d = 1, unique = false, rho = 1)),
    wide; unit = :unit, kernel_env = (; mesh), g_tol = 1e-7)
long_fit = gllvm(:(value ~ 0 + response +
    spatial(0 + response | coords, mesh = mesh, mode = :latent, d = 1)),
    long; unit = :unit, response = :response, kernel_env = (; mesh), g_tol = 1e-7)
@assert nobs(wide_fit) == nobs(long_fit) == 48
@assert isapprox(loglikelihood(wide_fit), loglikelihood(long_fit); atol = 1e-6)
unique_wide = gllvm(:(responses(t1, t2, t3) ~ 1 +
    spatial_latent(1 | coords, mesh = mesh, unique = true)),
    wide; unit = :unit, kernel_env = (; mesh), g_tol = 1e-7)
unique_long = gllvm(:(value ~ 0 + response +
    spatial(0 + response | coords, mesh = mesh, mode = :latent, unique = true)),
    long; unit = :unit, response = :response, kernel_env = (; mesh), g_tol = 1e-7)
scalar_wide = gllvm(:(responses(t1, t2, t3) ~ 1 + spatial(1 | unit, mesh = mesh)),
    wide; unit = :unit, kernel_env = (; mesh), g_tol = 1e-7)
scalar_long = gllvm(:(value ~ 0 + response + spatial(1 | unit, mesh = mesh)),
    long; unit = :unit, response = :response, kernel_env = (; mesh), g_tol = 1e-7)
predictions = predict(long_fit)
unique_training = predict(unique_long)
grid = (unit = ["s1", "interior"], response = ["t1", "t2"],
        x = [0.0, 0.22], y = [0.0, 0.32])
at_locations = predict(long_fit, grid)
fixed_means = predict(long_fit, grid; re_form = :zero)
training = predict(long_fit; se_fit = true)
coefficient_covariance = vcov(long_fit)
profile_ci = confint(long_fit; parm = "b_fix[1]", level = 0.90)
wald_ci = confint(long_fit; parm = "b_fix[1]", level = 0.90, method = :wald)
marginal_draws = simulate(unique_wide; nsim = 2, seed = 584)
fitted_draws = simulate(unique_long; nsim = 2, seed = 584, condition_on_RE = true)
fresh_draws = simulate(unique_long; nsim = 2, seed = 584, newdata = grid)
rank_rows = diagnostic_table(residuals(unique_long; type = :simulation_rank,
    nsim = 9, seed = 584, scale = :uniform, response = "t2"))
@assert size(marginal_draws) == size(fitted_draws) == (48, 2)
@assert size(fresh_draws) == (2, 2) && length(rank_rows.u) == 16

qq = predictive_check(unique_long; type = :rq_qq, residual_type = :simulation_rank,
    response = "t2", nsim = 19, seed = 584)
grouped = predictive_check(unique_wide; type = :stat_grouped,
    stat = :median, nsim = 19, seed = 584)
density_overlay = predictive_check(unique_long; type = :dens_overlay,
    response = "t2", nsim = 19, seed = 584)
@assert length(diagnostic_table(qq).residual) == 16
@assert length(diagnostic_table(grouped).group) == 3
@assert length(diagnostic_table(density_overlay).draw) == 16 * 20

spatial_shared = extract_Sigma(unique_wide; level = :spatial, part = :shared)
spatial_total = extract_Sigma(unique_long; level = :spatial)
spatial_diagonal = extract_Sigma(unique_long; level = :spatial, part = :unique)
spatial_omega = extract_Omega(unique_long; tiers = :spatial)
@assert spatial_omega.Omega == spatial_total.Sigma

spatial_rows = extract_Sigma_table(unique_wide; level = :spatial, entries = :offdiag)
spatial_pair = extract_correlations(unique_long; tier = :spatial,
    pair = ("t3", "t1"), method = "fisher-z", level = 0.90, n_eff = 16)
@assert length(spatial_rows) == 6 && length(spatial_pair) == 1
@assert only(spatial_pair).interval_status == "heuristic_unvalidated"
```

### R

```r
library(gllvmTMB)
wide <- read.csv("spatial-panel.csv")
nodes <- as.matrix(read.csv("spatial-nodes.csv"))
triangles <- as.matrix(read.csv("spatial-triangles.csv"))
geometry <- fmesher::fm_rcdt_2d_inla(loc = nodes, tv = triangles,
    extend = FALSE, refine = FALSE, delaunay = FALSE)
long <- reshape(wide, varying = c("t1", "t2", "t3"), idvar = "unit",
    v.names = "value", timevar = "response", times = c("t1", "t2", "t3"),
    direction = "long")
long <- long[order(match(long$unit, wide$unit), long$response), ]
mesh <- make_mesh(long, c("x", "y"), mesh = geometry)
control <- gllvmTMBcontrol(n_init = 12L, se = TRUE, optimizer = "optim",
    optArgs = list(method = "BFGS", control = list(reltol = 1e-16, maxit = 4000)),
    optimizer_passes = 8L)

wide_fit <- gllvmTMB(responses(t1, t2, t3) ~ 1 +
    spatial_latent(1 | coords, mesh = mesh, d = 1, unique = FALSE, rho = 1),
    wide, unit = "unit", family = gaussian(), control = control, silent = TRUE)
long_fit <- gllvmTMB(value ~ 0 + response +
    spatial(0 + response | coords, mesh = mesh, mode = "latent", d = 1),
    long, unit = "unit", response = "response", family = gaussian(),
    control = control, silent = TRUE)
stopifnot(nobs(wide_fit) == 48L, nobs(long_fit) == 48L,
          abs(as.numeric(logLik(wide_fit) - logLik(long_fit))) < 1e-6)
unique_wide <- gllvmTMB(responses(t1, t2, t3) ~ 1 +
    spatial_latent(1 | coords, mesh = mesh, unique = TRUE),
    wide, unit = "unit", family = gaussian(), control = control, silent = TRUE)
unique_long <- gllvmTMB(value ~ 0 + response +
    spatial(0 + response | coords, mesh = mesh, mode = "latent", unique = TRUE),
    long, unit = "unit", response = "response", family = gaussian(),
    control = control, silent = TRUE)
scalar_wide <- gllvmTMB(responses(t1, t2, t3) ~ 1 + spatial(1 | unit, mesh = mesh),
    wide, unit = "unit", family = gaussian(), control = control, silent = TRUE)
scalar_long <- gllvmTMB(value ~ 0 + response + spatial(1 | unit, mesh = mesh),
    long, unit = "unit", response = "response", family = gaussian(),
    control = control, silent = TRUE)
predictions <- predict(long_fit)
unique_training <- predict(unique_long)
grid <- data.frame(unit = c("s1", "interior"), response = c("t1", "t2"),
                   x = c(0.0, 0.22), y = c(0.0, 0.32))
at_locations <- predict(long_fit, newdata = grid)
fixed_means <- predict(long_fit, newdata = grid, re_form = ~0)
training <- predict(long_fit, se.fit = TRUE)
coefficient_covariance <- vcov(long_fit)
profile_ci <- confint(long_fit, parm = "b_fix[1]", level = 0.90)
wald_ci <- confint(long_fit, parm = "b_fix[1]", level = 0.90, method = "wald")
marginal_draws <- simulate(unique_wide, nsim = 2, seed = 584)
fitted_draws <- simulate(unique_long, nsim = 2, seed = 584, condition_on_RE = TRUE)
fresh_draws <- simulate(unique_long, nsim = 2, seed = 584, newdata = grid)
rank_rows <- residuals(unique_long, type = "simulation_rank",
    nsim = 9, seed = 584, scale = "uniform", trait = "t2")
stopifnot(identical(dim(marginal_draws), c(48L, 2L)),
          identical(dim(fitted_draws), c(48L, 2L)),
          identical(dim(fresh_draws), c(2L, 2L)), nrow(rank_rows) == 16L)

qq <- predictive_check(unique_long, type = "rq_qq", residual_type = "simulation_rank",
    trait = "t2", nsim = 19, seed = 584)
grouped <- predictive_check(unique_wide, type = "stat_grouped",
    stat = "median", nsim = 19, seed = 584)
density_overlay <- predictive_check(unique_long, type = "dens_overlay",
    trait = "t2", nsim = 19, seed = 584)
stopifnot(nrow(qq$data) == 16L, nrow(grouped$data) == 3L,
          nrow(density_overlay$data) == 16L * 20L)

spatial_shared <- extract_Sigma(unique_wide, level = "spatial", part = "shared")
spatial_total <- extract_Sigma(unique_long, level = "spatial")
spatial_diagonal <- extract_Sigma(unique_long, level = "spatial", part = "unique")
spatial_omega <- extract_Omega(unique_long, tiers = "spatial")
stopifnot(identical(spatial_omega$Omega, spatial_total$Sigma))

spatial_rows <- extract_Sigma_table(unique_wide, level = "spatial", entries = "offdiag")
spatial_pair <- extract_correlations(unique_long, tier = "spatial",
    pair = c("t3", "t1"), method = "fisher-z", level = 0.90, n_eff = 16)
stopifnot(nrow(spatial_rows) == 6L, nrow(spatial_pair) == 1L,
          spatial_pair$interval_status == "heuristic_unvalidated")
```

These fits give a log likelihood of about −42.01224. The R example uses
multiple starting points because a single start on this panel can converge
with its loadings near zero. Both examples fix spatial source strength
at `rho = 1`. The scalar fit is near zero spatial variance on this panel,
which makes its range weakly identified. The augmented fit estimates some
response-specific spatial variances near zero. Check fitted uncertainty before
interpreting those components. The explicit spatial formula
names continue to work in the same modelling workflow.
The quoted Julia route covers complete Gaussian training data with one
measurement per unit and response. Its `predict(fit)` gives conditional
estimates with the original unit and response keys. For new locations,
supply a long table with the fitted response-label column and the
coordinates named when building the mesh. The output keeps the input row
order. Coordinates outside the mesh produce a warning and a zero spatial
contribution. Omitting the coordinates warns and returns fixed means. Ask
for fixed means explicitly with `re_form = :zero` in Julia or
`re_form = ~0` in R.

Training-row standard errors use the fixed-effect block of the inverse
observed information in both packages. They have the same values for
conditional and fixed means and do not measure uncertainty in the spatial
field or in a new observation. Julia computes this block when requested
with `vcov(fit)` or `predict(fit; se_fit = true)`. In R the fitted model must
include the standard-error calculation. Both interfaces require point
predictions when you supply `newdata`.

The interval calls select the first fixed coefficient from the same fit.
On these quoted spatial models, the default profiles the likelihood while
reoptimizing the other parameters. Julia uses the same signed-root
interpolation as R at the profile cutoff. Request Wald limits explicitly to
use local curvature from the fixed-effect covariance. Interval widths can
differ for the same coefficient.

Each simulation column is one replicate. At the fitted units,
`simulate(fit)` redraws the spatial fields and observation noise.
Set `condition_on_RE = true` in Julia or `TRUE` in R to keep the fitted
fields fixed. Fresh-data draws add observation noise to the conditional
predictions at the supplied locations. Gaussian quantile residuals use
conditional means and the fitted observation standard deviation. The
simulation-rank example selects one response and uses conditional draws.
Set `condition_on_RE` to false for a rank check against the marginal model.

Display `qq` to compare the selected response's rank residuals with normal
quantiles. The grouped plot shows each observed median alongside the
simulated median and central 95% simulation interval. The density overlay
pools the draws for the selected response and compares them with the
observed density. In Julia, `diagnostic_table(qq)` returns the residual
rows behind the figure.

![Q–Q plot of simulated-rank residuals for response t2 from the fitted Gaussian spatial model](assets/spatial-rank-qq.svg)

For the dependent and latent formulas, `extract_Sigma` with the
`spatial` level reports the response covariance of the field coefficients.
The shared part comes from the fitted loadings. The unique part gives
one field variance per response, and the total adds that diagonal to the
shared matrix. The mesh then determines how this covariance projects to
locations. Independent Gaussian observation noise is a separate model
component.

Pass the spatial tier explicitly to `extract_Omega`. Its default
selection has no available tier on these spatial-only fits. The fixed-strength
scalar and independent formulas have no loading covariance and refuse the
spatial extraction in both packages.

The covariance table keeps both response names and both matrix indices.
Use the spatial level to select this field. The correlation report gives
point estimates by default. The selected pair above uses a Fisher-z
interval with an explicit effective sample size of 16. This example
shows how to supply that value. Spatial proximity can reduce effective
sample size, so the fitted unit count is a heuristic for interval
construction. A spatial bootstrap request uses the same Fisher-z limits
as the Wald spelling and reports the fallback in the method column.

### [Draw the supplied spatial mesh](@id paired-spatial-mesh-plot)

Read the [locations](assets/spatial-panel.csv), [nodes](assets/spatial-nodes.csv),
and [triangles](assets/spatial-triangles.csv). Mesh geometry is shared
by the wide and long models described above. Draw it before fitting
to inspect the observed locations and triangulation.

```r
library(gllvmTMB)
locations <- read.csv("spatial-panel.csv")
nodes <- as.matrix(read.csv("spatial-nodes.csv"))
triangles <- as.matrix(read.csv("spatial-triangles.csv"))
geometry <- fmesher::fm_rcdt_2d_inla(loc = nodes, tv = triangles,
  extend = FALSE, refine = FALSE, delaunay = FALSE)
mesh <- make_mesh(locations, c("x", "y"), mesh = geometry)
svg("spatial-mesh-r.svg")
plot(mesh, axes = TRUE, xlab = "East", ylab = "North")
dev.off()
```

```julia
using DelimitedFiles, GLLVModels
raw, _ = readdlm("spatial-panel.csv", ',', Any; header = true)
locations = (; x = Float64.(raw[:, 2]), y = Float64.(raw[:, 3]))
nodes, _ = readdlm("spatial-nodes.csv", ',', Float64; header = true)
triangles, _ = readdlm("spatial-triangles.csv", ',', Int; header = true)
mesh = make_mesh(locations, [:x, :y]; mesh = (nodes, triangles))
figure = GLLVModels.plot(mesh; axes = true, xlab = "East", ylab = "North")
open("spatial-mesh-julia.svg", "w") do io
    show(io, MIME"image/svg+xml"(), figure)
end
```

Both plots use equal scales for the two coordinate axes. Hollow points
mark the observations. A k-means mesh also marks its stored centres.


### Draw the fitted spatial range

For either the wide or long fitted spatial model above, draw the
range circle with equal coordinate scales. The radius is the fitted
practical range, `sqrt(8) / kappa`. A circle describes the isotropic
model assumption.

```julia
range_plot = plot_anisotropy(wide_fit)
range_plot_long = plot_anisotropy2(long_fit)
open(io -> show(io, MIME"image/svg+xml"(), range_plot), "spatial-range.svg", "w")
geometry = plot_anisotropy(long_fit; return_data = true)
```

```r
range_plot <- plot_anisotropy(wide_fit)
range_plot_long <- plot_anisotropy2(long_fit)
geometry <- plot_anisotropy(long_fit, return_data = TRUE)
```

Julia retains the mesh coordinate names on an ordinary formula fit.
For a matrix fit, supply `axes = (:longitude, :latitude)` to label
the coordinates explicitly. Both calls describe one fitted spatial range.

## Function reference

See [`spatial_cov`](@ref), [`relatedness_cov`](@ref), [`pedigree_to_A`](@ref),
and [`pedigree_to_Ainv_sparse`](@ref) for the full signatures.

## Known sampling covariance (experimental)

[`block_V`](@ref) builds the same block-diagonal sampling matrix as
gllvmTMB's `block_V`: within a study the block is compound symmetric in
the sampling standard deviations, and different studies are independent.
Use [`meta_V`](@ref) in a quoted Gaussian `gllvm` formula and pass
the matrix with `known_V`. The [paired wide and long examples](gllvmtmb-parity.md#paired-known-sampling-gaussian)
show how to align both covariance axes with the retained observations.
The Gaussian fit estimates a residual variance and adds it to the
known sampling covariance. The [Poisson fit](gllvmtmb-parity.md#paired-known-sampling-poisson)
adds the known sampling effect on the log predictor and integrates it
with Laplace. The older marker spellings `meta_known_V` and `meta` still work.

Use the [exact Gaussian two-kernel example](gllvmtmb-parity.md#paired-exact-kernel-pair)
when fixing the observation SD at zero. The two named components have
separate unique diagonals and [can use different ranks and explicit unit
weights](gllvmtmb-parity.md#paired-exact-mixed-kernel-pair). The optional known
sampling covariance enters the marginal without a numerical ridge.
[Retaining missing responses](gllvmtmb-parity.md#paired-exact-kernel-include)
keeps their prediction positions and uses the full sampling covariance input.

---

## Row-structured representations

| Use case                                           | `Σ_phy` source                             |
|----------------------------------------------------|---------------------------------------------|
| Species traits with shared evolutionary history    | Phylogenetic VCV from tree (`vcv`)          |
| Individual-level data with known pedigree          | [`pedigree_to_A`](@ref), or an NRM from another pedigree tool |
| Individual-level genomic data                      | GRM from marker tools (`rrBLUP`, PLINK)    |
| Spatially structured community or landscape data   | `spatial_cov(coords; ...)`                 |

In these row-structured models, pass the result as `Σ_phy` to `fit_gaussian_gllvm`.
The ordering and dimension must match the rows, not arbitrary observation groups. The
`has_phy_unique = true` flag activates per-trait structured signed scales (`σ_phy`);
`K_phy` activates structured latent axes (`Λ_phy`). Both can be used together.

## [Fixed covariance among source groups](@id fixed-source-groups)

The retained evidence includes six paired public-R/native fixed-source Gaussian
fits and targeted unit checks. It does **not** establish broad parity,
calibration or broad recovery. Explicit-source formulas have a separate, bounded
mean-design comparison described below; bridge support remains unverified. In a
retained `unique=true` case, near-zero curvature also means the current evidence
does not support a reliable uncertainty claim. The worked example below is a
deterministic analytic check, not a recovery simulation.

Here `Y` is traits × observed units. Each [`SourceCovariance`](@ref) supplies a
known SPD covariance `C` on source nodes and a units × nodes projection `P`.
Integer `groups` constructs a one-hot projection: each observed unit is assigned
to one source node. A source node may be unobserved, and sources can have
different numbers of nodes. The exact covariance is

```math
\operatorname{Cov}(\operatorname{vec}(Y)) =
\sigma_\varepsilon^2 I + \sum_r (P_r C_r P_r^\top) \otimes B_r.
```

The projection turns source-node covariance into unit covariance: `P` has one
row per observed unit and one column per source node, so `P*C*P'` is units ×
units. Its partner `B` is traits × traits. `mode=:latent` gives `B` a low-rank
loading structure (rank one by default); `:indep` gives each trait an
independent source variance; and `:dep` estimates a full lower-triangular
loading matrix. `unique=true` adds a trait-diagonal term only to a latent
source. `common=true` ties independent variances, or a latent source's unique
diagonal; it does not turn independent fields into one shared field. No jitter
or loading ridge is added. Mean coefficients and covariance coordinates are
optimized jointly; the default mean has one intercept per trait.

```@example fixed_sources
using GLLVModels, LinearAlgebra
groups = repeat(1:4; inner=3)
group_means = [-1.5, -0.5, 0.5, 1.5]
within = [-0.2, 0.0, 0.2]
observations = [
    0.7 + group_means[g] + within[j]
    for g in 1:4 for j in 1:3
]
Y = reshape(observations, 1, :)
C = Matrix{Float64}(I, 4, 4)
source = SourceCovariance(C;
    groups, name=:group, mode=:indep)
fit = fit_gaussian_sources(Y;
    sources=[source], g_tol=1e-7)
@assert fit.converged && fit.gradient_norm <= 1e-7 # hide
@assert isapprox(coef(fit)[1], 0.7; atol=1e-6) # hide
@assert isapprox(fit.sigma_eps^2, 0.04; atol=1e-6) # hide
@assert isapprox(only(fit.trait_covariances)[1, 1], 1.25 - 0.04 / 3; atol=1e-6) # hide
estimates = (
    intercept=only(coef(fit)),
    residual_variance=fit.sigma_eps^2,
    group_variance=
        only(fit.trait_covariances)[1, 1],
)
for (name, value) in pairs(estimates)
    println(name, ": ", round(value; digits=4))
end
println("status: ", fit.stopping_reason)
```

For this balanced four-group construction, the displayed intercept is `0.7`,
the residual variance is `0.04`, and the group-level trait variance is
`1.25 - 0.04 / 3`. These are analytic values from the deterministic construction:
they show how the output is read, not that the estimator recovers parameters in
general data.

When residual noise is specified independently, pass its standard deviation
explicitly. It remains fixed; `start`, `parameters` and `dof` then omit that
coordinate. The default continues to estimate residual noise.

```@example fixed_sources
fixed_noise = fit_gaussian_sources(
    Y; sources=[source],
    sigma_eps_fixed=0.2,
    g_tol=1e-7,
)
@assert fixed_noise.residual_fixed && fixed_noise.sigma_eps == 0.2 # hide
@assert fixed_noise.converged && fixed_noise.gradient_norm <= 1e-7 # hide
@assert dof(fixed_noise) == 2 # hide
println(
    "fixed residual SD: ",
    fixed_noise.sigma_eps,
)
println(
    "free parameters: ",
    dof(fixed_noise),
)
```

This option can represent reference models with fixed residual variance. It
does not infer the noise from data or resolve variance identification by itself.
Gradients and Hessians cover free coordinates only.

### Fixed predictors with explicit sources

For a measured site predictor, keep the source matrix explicit and describe the
mean with a Julia formula. Do not supply `K`: rank belongs to each source object.
The intercept expands to one coefficient per trait; `x` has a shared slope.

```@example fixed_sources
x = repeat([-1.0, 0.0, 1.0], 4)
Y_predictor = Y .+ 0.6 .* x'
with_predictor = gllvm(
    @formula(y ~ 1 + x),
    Y_predictor,
    (x=x,);
    sources=[source],
    sigma_eps_fixed=0.2,
    g_tol=1e-7,
)
@assert with_predictor.converged # hide
@assert isapprox(coef(with_predictor)[2], 0.8; atol=1e-6) # hide
labels = with_predictor.coefficient_names
estimates = round.(
    coef(with_predictor); digits=4,
)
for (label, value) in zip(labels, estimates)
    println(label, ": ", value)
end
```

The constructed response already has within-group slope `0.2`, so adding `0.6*x`
gives the displayed slope `0.8`. Fixed positive residual noise keeps this exact
mean construction well defined; this is an executable analytic example, not a
recovery claim. Categorical contrasts and interactions use StatsModels.

The direct equivalent supplies the **complete** design, without an implicit
intercept:

```@example fixed_sources
X = zeros(1, length(x), 2)
X[1, :, 1] .= 1
X[1, :, 2] .= x
with_design = fit_gaussian_sources(
    Y_predictor;
    sources=[source], X,
    coefficient_names=["trait_1", "x"],
    sigma_eps_fixed=0.2,
    g_tol=1e-7,
)
@assert isapprox(loglikelihood(with_design), loglikelihood(with_predictor); atol=1e-8) # hide
println("formula/design agreement: ",
    isapprox(
        coef(with_design),
        coef(with_predictor); atol=1e-8,
    ),
)
```

`X` may be traits × units × coefficients, or an equivalent matrix with one row
per entry of `vec(Y)` (traits vary fastest). Zero columns fix the mean at zero;
`y ~ 0` requests the same model. A full-rank saturated design requires fixed
positive residual noise. A long-table formula uses sorted site and trait levels;
**source projection rows must follow the sorted site order**, even if input rows
are shuffled. Predictor values must be constant within each site.

One retained public R 0.7.0 comparison checks a known-kernel independent source
with a shared slope through direct, wide-formula and reversed-long routes. It
compares the actual design, free parameters, likelihood and both engines' fit
health. This does not validate every predictor/source combination or the R bridge.

[`GaussianSourcesFit`](@ref) retains normalized likelihood, source snapshots,
copied mean design, coefficient labels, response shape, optimizer coordinates,
stopping reason, fresh gradient norm and Hessian
diagnostics. A positive Hessian does not prove identification or recovery;
near-zero curvature for the retained unique-`Ψ` case is specifically why no
uncertainty interpretation should be attached to this result.

This layer requires complete finite Gaussian responses, at least two units and
a nonzero residual after fitting the mean when residual noise is estimated.
With default trait intercepts, this requires variation in at least one trait.
With positive fixed residual noise, constant responses are also admitted. It uses dense factorization over **all response
cells**: quadratic memory and cubic factorization cost. Keep initial examples
small. It does not parse trees, pedigrees or meshes; estimate source kernels;
fit random source slopes or loading masks; handle missing or non-Gaussian
responses; parse R random-effect grammar; or provide bridge routes, new-unit
prediction or confidence intervals. For a
new analysis, first decide whether the covariance belongs to rows or source
groups, then start with a small fixed, complete Gaussian example and inspect
the convergence and gradient diagnostics before extending the model.

### Post-fit (`fit_phylo_dep_gllvm` pilot)

[`fit_phylo_dep_gllvm`](@ref) returns a [`GllvmFit`](@ref) with a row-phylogeny
block. For tips × sites Gaussian data, `predict`, `fitted`, `residuals`, `getLV`,
`loglikelihood`, `aic`, and `coef` follow the ordinary `GllvmFit` call patterns.
Public [`simulate`](@ref) refuses fits with an active phylogenetic loading block.

`predict`, `fitted`, `residuals`, and `getLV` use only the fixed effects and the
unit-tier factor. They leave out the phylogenetic row effect, which all sites share,
so the residuals of a tip need not be centred at zero, even when the model is right.
`coef` returns the fixed effects, and is empty for a fit made without `X`.

The fit does not store `Σ_phy`, so pass it again to `confint`, `vcov`, and
`stderror`. Without it, each of them raises an `ArgumentError`. If you did not
supply `Σ_phy` to the fit, rebuild the default from the tree:

```julia
Σ_phy = sigma_phy_dense(phy; σ²_phy = 1.0)   # the fitter's default
confint(fit, Y; Σ_phy = Σ_phy)
```

The results can still be `NaN` when the Hessian is not positive definite; check
`pd_hessian` in the `confint` result.

```@docs
SourceCovariance
GaussianSourcesFit
```
