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

For a Gaussian mesh model fitted with `spatial_indep`, `spatial_scalar`
(one shared field variance) or `fit_spde_gaussian`, check
`fit.converged` before interpreting the range or field scales. If those
estimates stay at their starting values and the likelihood is nearly
identical to the fixed-effects-only Gaussian likelihood at the fitted
residual variance, the fit can be on the no-field plateau. The convergence
check reports failure in this case.

The check has a limit. With a badly scaled response, the spatial scales can
move and still end at a poor fit that reports convergence. Rescale the
response to a standard deviation near 1, refit, and compare the
log-likelihoods after allowing for the change of scale. If a rescaled fit
still reports no field, the data may contain no detectable spatial field.

## When to choose a rank

Use the [rank-selection tutorial](rank-selection.md) for verified
`select_lv()` and `auto_rank(source)` workflows. In Julia, a
`SourceCovariance` contains a fixed kernel and the mapping from observations
to groups. A source marked with `auto_rank` varies across candidates. Other
sources keep their specified ranks. The selector holds the kernel fixed. See the
[paired formula examples](rank-selection.md#Write-the-phylogenetic-and-ordinary-terms-in-the-formula)
for matching R and Julia calls with numeric and automatic ranks.
