# Formula keyword grid

Choose a relationship between groups and a covariance between response traits.
This table follows the [gllvmTMB formula keyword grid](https://itchyshin.github.io/gllvmTMB/articles/api-keyword-grid.html).
It shows where a Julia fitting route exists and how to call it. Family, link,
modifier and scoring support can differ within a row.

- `indep` gives each trait its own variance. `common=true` ties the variances
  when that modifier is available.
- `dep` estimates a full trait covariance.
- `latent` estimates a rank-`d` trait covariance. `unique=true` adds
  trait-specific variances where supported.

The grouping kernel and the trait covariance describe different axes. For
non-Gaussian responses, these are covariances on the linear-predictor scale.

| Relationship between groups | Independent traits | Full trait covariance | Latent trait covariance |
|---|---|---|---|
| Ordinary groups | Quoted `indep(0 + trait \| group)` in `structure=`. | Quoted `dep(0 + trait \| group)` in `structure=`. | Fixed rank through the ordinary fitter's `K` or a latent source. Use `latent(..., d=...)` in the quoted formula for the verified phylogenetic-plus-ordinary and animal-plus-ordinary pairs. |
| Animal relatedness | Quoted `animal_indep` with a fixed labelled matrix and complete Gaussian responses. | Quoted `animal_dep` with the same inputs. | Quoted `animal_latent(group, A=A, d=1)` paired with ordinary `latent` for the fixed-matrix model. Use numeric ranks, or automatic BIC with complete Gaussian responses. Supply a positive fixed observation SD for one measurement per group, or estimate it with repeated measurements. Gaussian–NB2 and Gaussian–Gamma–NB2 mixtures with repeated measured Gaussian responses also support BIC and whole-group blocked CV. `fit_kernel_latent_gllvm(Y, A, animal_index, d)` also supports the single Gaussian source. `fit_animal_latent_gllvm` relates the response rows themselves. |
| Phylogenetic | Quoted `phylo_indep` with a fixed labelled matrix and complete Gaussian responses. | Quoted `phylo_dep` with the same inputs. | `fit_phylo_latent_gllvm` for the fixed-rank Gaussian tree or supplied-matrix model. Use the quoted `gllvm` formula with a fixed labelled kernel for the verified pair with ordinary `latent`. |
| Spatial mesh | `spatial_indep` on the Gaussian mesh route. | `spatial_dep` on its documented mesh route. | Use the dedicated `spatial_latent` fitter with a numeric rank and mesh inputs. For a precomputed spatial covariance, use the fixed-kernel `kernel_latent` formula interface. Automatic selection can compare eligible supplied kernels through `SourceCovariance`. |
| Supplied kernel | `kernel_indep` in the quoted Gaussian structure interface, or `SourceCovariance` with `mode=:indep`. | `kernel_dep` in the quoted Gaussian structure interface, or `SourceCovariance` with `mode=:dep`. | `kernel_latent` in the quoted Gaussian structure interface. The source-based rank selector compares candidates for eligible fixed kernels. |
| Temporal within series | `temporal_indep` passed as `temporal=` to `fit_temporal_gllvm`. | `temporal_dep` passed as `temporal=` to `fit_temporal_gllvm`. | `temporal_latent` on the documented rank-one temporal route. |

The quoted structure interface is `fit_gaussian_structured(Y, data;
structure=[:(...)])`. See [Structured dependence](structured-dependence.md)
for the supported fitting paths and [Temporal covariance](temporal.md) for
series, occasion and replication requirements.

A fit is on the *no-field plateau* when it behaves as if the model had no
spatial field, because the range and field scales never moved from their
starting values.

For a Gaussian mesh model fitted with `spatial_indep`, `spatial_scalar`
(one shared field variance) or `fit_spde_gaussian`, check the `converged`
field of the fit (`fit.converged`) before interpreting the range or field
scales. If those estimates stay at their starting values and the likelihood
is nearly identical to the fixed-effects-only Gaussian likelihood at the
fitted residual variance, the fit is on the no-field plateau, and
`fit.converged` is `false` even when the optimizer reported success.

The check has a limit. With a badly scaled response, the spatial scales can
move and still end at a poor fit that reports convergence. Rescale the
response to a standard deviation near 1, refit, and compare the
log-likelihoods after allowing for the change of scale. Dividing every
response by a constant `s` raises a Gaussian log-likelihood by
`N * log(s)`, where `N` is the number of observed responses. To compare
with the fit on the original scale, subtract `N * log(s)` from the
log-likelihood of the rescaled fit. If a rescaled fit still reports no
field, the data may contain no detectable spatial field.

The example below simulates 60 sites, multiplies the response by 10,000,
and fits the same model before and after rescaling. The first fit sets
`τ_init = 1.0`, an absolute start that is far off for this response. Without
`τ_init`, the start follows the variance of the response.

```julia
using GLLVModels, LinearAlgebra, Random, Statistics

rng = Xoshiro(7)
M = 60
locs = rand(rng, M, 2)
nodes, tris = spde_mesh_grid(locs; nx = 8, ny = 8)
Cdiag, G = spde_fem(nodes, tris)
A = spde_projector(nodes, tris, locs)
Q = spde_precision(Cdiag, G, 3.0, 0.3)
u = cholesky(Symmetric(Matrix(Q))).U \ randn(rng, size(nodes, 1))
y = 10_000 .* (1.0 .+ A * u .+ 0.2 .* randn(rng, M))   # a badly scaled response

bad = fit_spde_gaussian(y, nodes, tris, locs; τ_init = 1.0)
bad.converged

s = std(y)
good = fit_spde_gaussian(y ./ s, nodes, tris, locs)
good.converged

# Compare on the original scale: subtract N * log(s) from the rescaled fit.
(original_scale_fit = bad.loglik, rescaled_fit_adjusted = good.loglik - M * log(s))

# The rule itself, checked on the plain Gaussian log-likelihood with no field.
iid_loglik(v) = -0.5 * (length(v) * log(2pi * var(v; corrected = false)) + length(v))
(rise_in_loglik = iid_loglik(y ./ s) - iid_loglik(y), n_log_s = M * log(s))
```

In the run used for this guide, `bad.converged` is `false` and
`good.converged` is `true`. After the adjustment, the rescaled fit has a
log-likelihood of about -556.2, against about -583.9 for the original-scale
fit, so the rescaled fit is the better one. The last two numbers match
(both about 499.26), which confirms the `N * log(s)` rule.

## When to choose a rank

Use the [rank-selection tutorial](rank-selection.md) for verified
`select_lv()` and `auto_rank(source)` workflows. In Julia, a
`SourceCovariance` contains a fixed kernel and the mapping from observations
to groups. A source marked with `auto_rank` varies across candidates. Other
sources keep their specified ranks. The selector holds the kernel fixed. See the
[paired formula examples](rank-selection.md#Write-the-phylogenetic-and-ordinary-terms-in-the-formula)
for matching R and Julia calls with numeric and automatic ranks.
