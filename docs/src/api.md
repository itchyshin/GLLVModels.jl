# API Reference

This page documents the public API of `GLLVModels.jl`, categorized by functional domain.

---

## Model Fitting

### Outer optimizer selection

The ordinary Gaussian, Poisson Laplace, shared-dispersion NB2 Laplace, and
per-trait NB2 Laplace fitters accept `optimizer = nothing` (the unchanged
historical default), `optimizer = :lbfgs` / `:bfgs`, or a configured
`Optim.LBFGS()` / `Optim.BFGS()` object. An explicit choice runs that method
directly; it does not invoke the Poisson/NB2 legacy BFGS continuation. For the
default per-trait NB2 formula route, explicit LBFGS also skips the historical
BFGS Poisson-ridge polish, while explicit BFGS uses BFGS for each executed
stage. Use `optimizer_info(fit)` to inspect the immutable per-fit receipt,
including the requested and actual method, derivative path, controls, and each
outer attempt. `select_lv` carries the request to each candidate fit.

This option does not select inner latent-mode or AGHQ solvers. Explicit choices
are refused on AGHQ/adaptive, variational, composite/grouped-covariance,
phylogenetic, row-effect, pervar, and other family routes. Profile and bootstrap
interval refits are also refused for fits made with an explicit optimizer,
because those internal refits do not yet forward the selected method; use the
historical default fit for those interval methods.

### Unified & General Fitters

The explicit Gaussian `phylo=PrecisionPhy` route supports precision-only
`residual_mode=:trait` (default) or `:shared`, and so does the joint route with
ordinary grouping terms. See the [developer guide](precision-bridge-development.md)
for the Julia-side interface, interval diagnostics, and the fact that this model
is not currently available through the public R bridge. Both routes, and
`fit_phylo_latent_gllvm`, also take `reml = true` (experimental); see
[REML with a tree or pedigree](@ref reml-tree).

`fit_phylo_latent_gllvm` is the named twin of gllvmTMB's bare Gaussian
`phylo_latent(species, d = K)`: species matched by label, a `tree` (Newick or
`AugmentedPhy`, polytomies admitted) or a labelled dense `vcv` / `A` with R's
`1e-8` ridge (`Ainv` is inverted first, as R's keyword does), one shared
residual, and R's refusals. `rho != 1` is refused by a labelled Julia scope fence.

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
See the [paired R and Julia examples](rank-selection.md).

`fit_phylo_latent_poisson_gllvm` is the Poisson counterpart (gllvmTMB
`phylo_latent(species, d = K, tree = tree, unique = FALSE)` with `family = poisson()`):
a separate function, so the Gaussian signature is unchanged. Log link only, tree source
only, no covariates, no unique term; the phylogenetic fields are integrated out by a joint
Laplace approximation over the augmented tree nodes. Compare with R on `loglik`, `beta`
and the rotation-free `Sigma_phy = Lambda * Lambda'`.

EXPERIMENTAL: `fit_dep_gllvm(Y, unit)` and [`fit_indep_gllvm`](@ref) are the replicated
Gaussian unit tier: unstructured (`dep`) or diagonal (`indep`) trait
covariance across units, plus one isotropic observation residual
`sigma_eps`. `unit` has one entry per column of `Y`. At least two units are
required, and at least one unit is observed more than once, so `sigma_eps`
is separate from `Sigma_B`. The one-argument [`fit_dep_gllvm`](@ref)`(Y)`
matrix fitter is unchanged. The exact marginal likelihood is
[`unit_tier_gaussian_loglik`](@ref).


```@docs
fit_gllvm
gllvm
fit_gllvm_cov
fit_dep_gllvm
fit_indep_gllvm
unit_tier_gaussian_loglik
UnitTierGaussianFit
fit_phylo_dep_gllvm
fit_phylo_latent_gllvm
fit_phylo_latent_poisson_gllvm
PhyloLatentPoissonFit
phylo_rr
phylo_latent
PhyloLatentKeyword
phylo_indep
fit_phylo_latent_keyword
fit_gr_keyword
GrKeyword
GLLVModels.gr
GLLVModels.spde
GLLVModels.VP
GLLVModels.SpatialIndepKeyword
fit_animal_dep_gllvm
fit_animal_latent_gllvm
fit_spatial_dep_gllvm
fit_kernel_indep_gllvm
fit_kernel_dep_gllvm
fit_kernel_latent_gllvm
fit_mixed_gllvm
fit_gaussian_gllvm
fit_gaussian_pervar_gllvm
fit_gaussian_sources
optimizer_info
convergence_status
boundary_params
heywood_traits
OptimizerRecord
OptimizerStage
GroupingTerm
GroupedGaussianFit
grouped_gaussian_intervals
grouped_gaussian_variance_profile
PrecisionMultivariateFit
precision_multivariate_intervals
JointPhyloGroupedGaussianFit
joint_phylo_grouped_intervals
GroupedNonGaussianFit
grouped_nongaussian_intervals
fit_gaussian_reml
fit_twolevel_gaussian
fit_latent_unique_unit_gaussian
fit_gaussian_mi_fiml
miss_control
GLLVModels.MissControl
impute_model
GLLVModels.ImputeModel
fit_gaussian_mi_phylo
phylo_signal_mi
fit_gllvm_mi
fit_gllvm_mi_multi
fit_mi_discrete_gllvm
MiDiscreteFit
```

### Loading ridge path

`ridge_path` cold-refits the closed-form Gaussian model at each positive ridge
scale in `tau`, including `Inf` for unpenalised maximum likelihood, and records
the per-trait maximum absolute loading and unit-tier communality. A finite
`tau` is supported on the intercept-only Gaussian route only.

```@docs
ridge_path
GllvmRidgePath
```

### Discrete & Count Response Fitters

```@docs
fit_poisson_gllvm
fit_nb_gllvm
fit_nb1_gllvm
fit_gp1_gllvm
fit_compoisson_gllvm
fit_binomial_gllvm
fit_beta_binomial_gllvm
fit_truncated_poisson_gllvm
fit_censored_poisson_gllvm
fit_truncated_nbinom2_gllvm
fit_truncated_nbinom2_gllvm_pertrait
fit_truncated_nbinom1_gllvm
```

### Continuous, Proportion & Ordinal Fitters

Ordinal fitters accept only `LogitLink()` and `ProbitLink()`. Unsupported links
raise `ArgumentError` before response access; the R 0.7.0 `ordinal_probit()`
family uses `ProbitLink()`. As of gllvmTMB 0.7.1, R also has `ordinal_logit()`
(`family_id` 20), the direct twin of Julia's default logit model; see
[`ordinal_logit`](@ref).

```@docs
fit_beta_gllvm
fit_gamma_gllvm
fit_gengamma_independent
fit_exponential_gllvm
fit_studentt_gllvm
fit_lognormal_gllvm
fit_tweedie_gllvm
fit_ordinal_gllvm
fit_ordinal_gllvm_pertrait
fit_ordinal_gllvm_pertrait_cov
fit_ordered_beta_gllvm
fit_multinomial_gllvm
fit_multinomial_gllvm_latent
multinomial_latent_marginal_loglik
MultinomialLatentFit
```

### Two-Part & Zero-Inflated Fitters

```@docs
fit_delta_lognormal_gllvm
fit_delta_gamma_gllvm
fit_hurdle_poisson_gllvm
fit_hurdle_nb_gllvm
fit_beta_hurdle_gllvm
fit_zip_gllvm
fit_zip_gllvm_cov
fit_zinb_gllvm
fit_zinb_gllvm_cov
fit_zib_gllvm
fit_zib_gllvm_cov
fit_zi_gllvm
```

### Grouped Dispersion & Covariate-Extended Fitters

```@docs
fit_nb_gllvm_grouped
fit_nb_gllvm_grouped_cov
fit_nb1_gllvm_grouped
fit_nb1_gllvm_grouped_cov
fit_beta_gllvm_grouped
fit_beta_gllvm_grouped_cov
fit_gamma_gllvm_grouped
fit_gamma_gllvm_grouped_cov
fit_tweedie_gllvm_grouped
fit_beta_binomial_gllvm_grouped
fit_beta_binomial_gllvm_grouped_cov
fit_gllvm_speciescov
fit_fourthcorner_gllvm
fit_roweffect_gllvm
fit_row_random_gllvm
fit_constrained_gllvm
fit_concurrent_gllvm
fit_rrr_gllvm
fit_quadratic_gllvm
fit_gaussian_random_slope
fit_per_trait_random_slope_gaussian
fit_poisson_random_slope
```

### Variational Approximation (VA) Fitters

```@docs
fit_poisson_gllvm_va
fit_binomial_gllvm_va
fit_nb_gllvm_va
fit_beta_gllvm_va
fit_gamma_gllvm_va
fit_exponential_gllvm_va
fit_delta_gamma_gllvm_va
```

### Initializers & Solvers

```@docs
ppca_init
em_fa
GLLVModels.pack_lambda
GLLVModels.unpack_lambda
GLLVModels.rr_theta_len
GLLVModels.rotate_to_lower_triangular
GLLVModels.low_rank_chol
GLLVModels.LowRankPlusDiagChol
```

---

## Experimental fixed-effect priors

[`fixed_effect_priors`](@ref) builds the same link-aware normal prior table as
R's `fixed_effect_priors()` (logit or probit latent-variance reference SDs).
It does not fit a model. [`gllvmTMBcontrol`](@ref) carries that table, or the
existing `priors` table, into [`fit_gllvm`](@ref) and [`gllvm`](@ref). Finite-SD
rows become that prior table. Gaussian fits remain intercept-only
(`family = Normal()`, `K = 0`). Binomial Laplace fits accept the same rows,
including a shared slope on `@formula(y ~ 1 + x)`. As an experimental
route, an eligible loadings-only binomial AGHQ fit accepts the intercept rows; the penalty is added outside
the quadrature and `loglik` is the unpenalized AGHQ marginal at the same node
count. Ridge rows, Gaussian latent
rank, Gaussian covariates, and the rest of `gllvmTMBcontrol` are outside this
slice. `confint` on a penalized Binomial fit stays refused.

```@docs
fixed_effect_priors
FixedEffectPriorTable
gllvmTMBcontrol
GllvmTMBControl
```

---

## Post-Fit & Ordination

For named covariance sources, see [Choose latent ranks](rank-selection.md)
for complete candidate grids, failed fits, and selection diagnostics.
For structured right-censored Poisson counts, `N` gives the censoring
limits and `mask` or `missing` in either matrix identifies unmeasured cells.

```@docs
getLV
getLoadings
rotation
ordination
ordiplot
plot_Sigma_table
plot_Sigma_heatmap
plot_correlations
ordination_uncertainty
extract_latent_scores
select_lv
auto_rank
cv_gllvm
simulate
predict
residuals
fitted
coef_table
column_coef
phylo_coef
animal_coef
kernel_coef
spatial_coef
ColumnCoefTerm
ColumnCoefTable
GaussianColumnCoefFit
fit_gaussian_column_coef
loglikelihood
aic
bic
gllvm_anova
dof
nobs
stderror
vcov
coeftable
coef
lognormal_response_mean
observed_mask
```

---

## Inference & Confidence Intervals

```@docs
confint
profile_ci
loading_profile
confirmatory_lambda
suggest_lambda_constraint
suggest_lambda_constraints
bootstrap_ci
calibrated_confset
transformed_wald_ci_derived
correlation_wald_ci
communality_wald_ci
icc_wald_ci
phylo_signal_wald_ci
chibar2_pvalue
variance_lrt
profile_ci_variance
confint_spde_latent
confint_speciescov
confint_fourthcorner
confint_rrr
confint_constrained
confint_lv_effects
bridge_fit
bridge_capabilities
```

---

## Covariance & Summary Extractors

```@docs
sigma_y_site
communality
correlation
phylo_signal
link_residual
repeatability
communality_B
communality_W
correlation_B
correlation_W
row_effects
extract_lv_effects
lv_effects
extract_Gamma
coevolution_gamma
```

---

## Structured Covariance Builders

### Known sampling covariance (experimental)

`block_V` builds the block-diagonal sampling matrix gllvmTMB calls `V`.
`meta_V` and `meta_known_V` are the formula markers. The Gaussian marginal
`σ² I + V` (with gllvmTMB's `1e-8` diagonal ridge), the Poisson log-link
Laplace fit (the same ridge, `V` on the linear predictor), and the
`known_sigma_eps = 0` paired-kernel marginal are fit internally and are
not exported. `@formula` does not desugar `meta_V`.

```@docs
block_V
meta_V
meta_known_V
MetaVTerm
GLLVModels._fit_gaussian_known_v
GLLVModels._fit_gaussian_known_v_latent
GLLVModels._fit_poisson_known_v
GLLVModels._exact_pair_marginal_nll
GLLVModels._fit_gaussian_exact_pair
```

### Spatial & SPDE Models

The Gaussian mesh fitters also take `reml = true` (experimental); see
[REML for spatial fields](@ref reml-spatial).

```@docs
spatial_cov
spde_fem
spde_precision
spde_projector
matern_correlation
spde_mesh_grid
spde_mesh_delaunay
GllvmTMBMesh
make_mesh
get_crs
add_utm_columns
fit_spde_gaussian
fit_spde_latent_gllvm
spatial_latent
spatial_indep
spatial_scalar
spatial_dep
SPDEIndepFit
predict_spatial
```

### Phylogenetic & Coevolution Models

```@docs
relatedness_cov
pedigree_to_A
pedigree_to_Ainv_sparse
fit_phylo_gaussian
fit_phylo_glm
fit_coevolution_gaussian
fit_coevolution_blockna
fit_coevolution_glm
make_cross_kernel
augmented_phy
PrecisionPhy
precision_logdet_check
phylo_precision_payload
admit_phylo_precision_payload
random_balanced_tree
sigma_phy_dense
node_grad
node_dσ_phy_only
node_blups
NodePerSpecies
build_node_perspecies
grad_node_perspecies
FelsensteinContrasts
felsenstein_contrast_matrix
felsenstein_contrasts
contrast_transform
EdgePhy
edge_phy
sigma_phy_dense_edge
log_det_Q
solve_Q
Q_times_x
path_membership
simulate_branch_re
branch_re_cache
branch_blups
branch_re_profile_negll
fit_branch_re
fit_branch_re_dense
clade_edges
find_clade_root
clade_detection
build_AnB_sparse
solve_AnB
blup_phylo_sparse
em_fit_phylo
fit_em_phylo
em_observed_information
em_fit_phylo_squarem
fit_phylo_squarem
edge_W_diag
Q_perbranch
simulate_relaxed_bm
estep_edge_moments
shrink_logrates
fit_relaxed_clock
spearman
shrinkage_factor
welch_t
rank_sum_z
excess_kurtosis
qq_max_dev
```

### Likelihood & Gradient Kernels

```@docs
GLLVModels.gaussian_marginal_loglik
GLLVModels.gaussian_profile_nll
GLLVModels.gaussian_nll_packed
GLLVModels.gaussian_lv_nll_packed
GLLVModels.binomial_marginal_loglik_laplace
GLLVModels.binomial_lv_nll_packed
binomial_laplace_grad
GLLVModels.poisson_marginal_loglik_laplace
GLLVModels.poisson_lv_nll_packed
poisson_laplace_grad
GLLVModels.nb_marginal_loglik_laplace
GLLVModels.nb_lv_nll_packed
nb_laplace_grad
GLLVModels.gamma_marginal_loglik_laplace
GLLVModels.gamma_lv_nll_packed
gamma_laplace_grad
GLLVModels.beta_marginal_loglik_laplace
GLLVModels.beta_lv_nll_packed
beta_laplace_grad
GLLVModels.ordinal_marginal_loglik_laplace
GLLVModels.ordinal_lv_nll_packed
GLLVModels.marginal_loglik_laplace
GLLVModels.laplace_loglik_site
GLLVModels.marginal_loglik_laplace_mi
GLLVModels.marginal_loglik_laplace_xs
GLLVModels.laplace_loglik_site_mi
GLLVModels.laplace_loglik_site_xs
gaussian_reml_loglik
gaussian_grouped_intercept_loglik
twolevel_marginal_loglik
unit_latent_unique_marginal_loglik
random_slope_marginal_loglik_laplace
gaussian_pervar_marginal_loglik
compoisson_marginal_loglik_laplace
compoisson_logpdf
compoisson_logz
gaussian_marginal_loglik_sparse_phy
phylo_glm_marginal_loglik
coevolution_glm_marginal_loglik
gaussian_marginal_loglik_contrasts
gaussian_marginal_loglik_edge_phy
mixed_marginal_loglik_laplace
truncated_poisson_marginal_loglik_laplace
GLLVModels.censored_poisson_marginal_loglik_laplace
GLLVModels.censored_bounds_to_YN
truncated_nbinom2_marginal_loglik_laplace
truncated_nbinom1_marginal_loglik_laplace
truncated_nbinom2_pertrait_marginal_loglik_laplace
gp1_marginal_loglik_laplace
nb1_marginal_loglik_laplace
nb_grouped_marginal_loglik_laplace
beta_grouped_marginal_loglik_laplace
gamma_grouped_marginal_loglik_laplace
nb1_grouped_marginal_loglik_laplace
tweedie_grouped_marginal_loglik_laplace
studentt_marginal_loglik_laplace
lognormal_marginal_loglik
exponential_marginal_loglik_laplace
tweedie_marginal_loglik_laplace
tweedie_logpdf
gengamma_logpdf
gengamma_independent_loglik
tweedie_cdf
delta_lognormal_marginal_loglik_laplace
hurdle_poisson_marginal_loglik_laplace
hurdle_nb_marginal_loglik_laplace
delta_gamma_marginal_loglik_laplace
beta_hurdle_marginal_loglik_laplace
zip_marginal_loglik_laplace
zi_marginal_loglik_laplace
zinb_marginal_loglik_laplace
zib_marginal_loglik_laplace
row_random_marginal_loglik_laplace
constrained_marginal_loglik_laplace
rrr_marginal_loglik
quadratic_marginal_loglik_laplace
ordered_beta_marginal_loglik_laplace
GLLVModels.ordered_beta_logp
betabinomial_marginal_loglik_laplace
betabinomial_grouped_marginal_loglik_laplace
GLLVModels.betabinomial_logp
GLLVModels.twopart_marginal_loglik_laplace
GLLVModels.twopart_loglik_site
GLLVModels.multinomial_loglik
GLLVModels.multinomial_eta
GLLVModels.unpack_multinomial
GLLVModels.multinomial_pack_len
GLLVModels.proportions
GLLVModels.aghq_grid
GLLVModels.aghq_grid_ok
GLLVModels.aghq_stage1a_marginal_loglik
GLLVModels.aghq_stage1a_loglik_site
GLLVModels.AGHQGrid
beta_marginal_loglik_va
delta_gamma_marginal_loglik_va
poisson_marginal_loglik_va
binomial_marginal_loglik_va
nb_marginal_loglik_va
gamma_marginal_loglik_va
exponential_marginal_loglik_va
spde_gaussian_marginal_loglik
spde_latent_marginal_loglik
GLLVModels.takahashi_selinv
GLLVModels.takahashi_diag
GLLVModels.build_sparse_phy_state
GLLVModels.leaf_block_inv
make_phy
GLLVModels.profile_recover
GLLVModels.profile_ci_derived
GLLVModels.bootstrap_ci_derived
```

---

## Temporal Covariance Source

One AR1 or OU temporal source on long data, the twin of gllvmTMB's
`temporal_indep()`, `temporal_dep()` and `temporal_latent()`, alone or beside
ordinary `unit` / `unit_obs` terms. The cross-source cells and the wide
`traits()` form are not available yet; see the
[temporal reference page](temporal.md). `fit_temporal_gllvm` also takes `reml = true`
(experimental); see [REML](@ref reml-temporal).

```@docs
temporal_indep
temporal_dep
temporal_latent
TemporalTerm
fit_temporal_gllvm
TemporalGaussianFit
TemporalContractError
extract_temporal
forecast_temporal
profile_temporal
bootstrap_temporal
compare_temporal
update
```

## Types & Link Functions

### Link Functions

```@docs
LogitLink
ProbitLink
CLogLogLink
IdentityLink
LogLink
InverseLink
GLLVModels.linkinv
GLLVModels.linkfun
GLLVModels.mu_eta
```

### Fit Result Types

```@docs
GllvmFit
GllvmModel
GllvmCovFit
GllvmSpeciesCovFit
PoissonFit
TruncatedPoissonFit
CensoredPoissonFit
NBFit
TruncatedNegBin2Fit
TruncatedNegBin2PerTraitFit
TruncatedNegBin1Fit
NB1Fit
NBGroupedFit
NBGroupedCovFit
NB1GroupedFit
NB1GroupedCovFit
BinomialFit
BetaFit
BetaGroupedFit
BetaGroupedCovFit
BetaBinomialFit
BetaBinomialGroupedFit
BetaBinomialGroupedCovFit
GammaFit
GammaGroupedFit
GammaGroupedCovFit
GenGammaFit
ExponentialFit
OrdinalFit
OrdinalPerTraitFit
OrdinalPerTraitCovFit
TweedieFit
TweedieGroupedFit
TweediePerTraitPowerFit
StudentTFit
LognormalFit
MultinomialFit
DeltaLogNormalFit
DeltaGammaFit
HurdlePoissonFit
HurdleNBFit
BetaHurdleFit
OrderedBetaFit
ZIPFit
ZiFit
ZI_LAPLACE_EIGMIN_FLOOR
ZIPCovFit
ZINBFit
ZINBCovFit
ZIBFit
ZIBCovFit
GP1Fit
COMPoissonFit
PhyloGaussianFit
PhyloGLMFit
CoevolutionGLMFit
SPDEGaussianFit
SPDELatentFit
TwoLevelFit
UnitLatentUniqueGaussianFit
GaussianREMLFit
GaussianREMLModelFit
GaussianREMLTermsFit
GaussianRandomSlopeFit
PerTraitRandomSlopeFit
PoissonRandomSlopeFit
GaussianPerVarFit
FourthCornerFit
ConstrainedOrdinationFit
ConcurrentOrdinationFit
RRRFit
QuadraticFit
RowEffectFit
RowRandomFit
MixedFamilyFit
BranchREFit
BranchRECache
RelaxedClockFit
EMPhyloFit
AnBSparseSolver
AugmentedPhy
GllvmCoefTable
LVSelection
GllvmAnovaTable
CVResult
```

### Integrated species distribution models

Several named data sources (presence-only count streams, detection/non-detection
surveys) observe one ecological linear predictor per unit and trait. This is the
Julia twin of gllvmTMB's `gllvmTMB(..., family = isdm_sources(...))` at the P1 pin:
non-spatial, Laplace, point fit. Everything it reports is relative intensity.
`latent(0 + trait | unit, d = K)` carries R's default per-trait unit-level unique
variance (`unique = TRUE`, gllvmTMB's `theta_diag_B`), so the between-unit trait
covariance is `Λ Λ' + diag(exp(2 theta_diag_B))`; it is identified with at least
`2K + 1` traits. `unique = FALSE` fits the loadings-only model.

```@docs
isdm_sources
isdm_source
IsdmSources
IsdmSource
isdm_table
IsdmTable
fit_isdm_gllvm
IsdmFit
isdm_marginal_loglik_laplace
predict(::IsdmFit)
fitted(::IsdmFit)
```

### Family & Distribution Markers

```@docs
StudentTFamily
StudentT
Lognormal
Multinomial
DeltaLogNormal
DeltaGamma
HurdlePoisson
HurdleNB
BetaHurdle
OrderedBeta
Ordinal
ordinal_logit
OrdinalLogit
ZIPoisson
ZINegBin
GLLVModels.ZINB
ZIB
zi_poisson
zi_nbinom2
zi_binomial
ZiPoisson
ZiNbinom2
ZiBinomial
BetaBinom
COMPoisson
GeneralizedPoisson1
TruncatedPoisson
CensoredPoisson
TruncatedNegBin2
TruncatedNegBin1
NB1
gengamma
GenGamma
```

## Experimental Poisson quadrature

Ordinary log-link Poisson models can opt into adaptive Gauss–Hermite
quadrature (AGHQ), which integrates over latent scores using a grid adapted to
each site's conditional mode. Responses are rows and sites are columns:

```julia
fit = fit_poisson_gllvm(Y; K=2, aghq=5)
fit.integration.actual                 # :aghq or :laplace
fit.integration.reason                 # stopping or fallback reason (see below)
fit.integration.result                 # retained optimization attempts
predict(fit, Y)                         # conditional rates, including offsets
confint(fit, Y; parm="beta")            # fitted frozen-node objective
```

`aghq=false` remains the default. `aghq=1` follows Laplace; `true` or `:auto`
selects five nodes per axis, declining at 20 response traits. This route is
unpenalized and requires one ordinary loadings-only block, a log link and
1–5 latent dimensions. Predictor-informed latent scores and ineligible direct
requests retain Laplace with a visible reason. Other families and structured
routes are not qualified by this Poisson implementation.

With `aghq=false`, a `1 <= K <= 3` log-link fit is also audited after fitting: if the Laplace `loglik` is more
than 2 units above the 9-node adaptive Gauss-Hermite value at the fitted parameters, one warning is issued. The fit is not
refitted and nothing it returns changes (gllvmTMB refits by default; this package only warns).

**Laplace is kept when no AGHQ estimate exists.** If the selected quadrature run never
left its start and did not converge, every AGHQ fitter returns the Laplace fit with
`fit.integration.actual == :laplace`, `fit.integration.reason` equal to that run's own
stop reason, and one warning; `fit.integration.result.usable` is `true`, which
distinguishes it from the fallback after a run with no usable result (reason
`:adaptation_failed`). `fit.converged` then refers to the returned Laplace fit, and can
be `true` while `fit.integration.result.selected.converged` is `false`. The ordinal fitter
additionally keeps a converged Laplace fit when its run moved but stopped on
`:adaptation_failed` or `:optimizer_failed`; the other fitters keep the moved point in that
case. The unmoved rule is exact: a move of exactly zero is discarded, a small nonzero
move is kept. A request that only evaluates AGHQ at the Laplace estimate
(`aghq_control=(n_adapt=1,)`) therefore returns the Laplace log-likelihood.

Convergence refers to the final **frozen-node surrogate gradient**; it does
not establish stationarity of an objective that differentiates through moving
nodes. Wald and profile intervals use that same frozen objective. Bootstrap
refits retain failed attempts; recovery and coverage validation remain pending.
Stored masks and offsets are used for the original data. For changed data with
nonzero offsets, supply the offset explicitly. Inspect `fit.converged` and
`fit.integration` before interpreting a result.

## Experimental binomial quadrature

For successes out of known trials, supply `N` with the same responses × sites
shape as `Y`. Omit `N` only for Bernoulli observations. The ordinary binomial
route accepts logit, probit and complementary-log-log links, with the same
node controls and frozen-node convergence rule as the Poisson route.

```julia
using GLLVModels
Y = [0 1 2 3 1 2 0 1; 1 2 3 1 0 2 1 3]
N = fill(3, size(Y))
fit = fit_binomial_gllvm(Y; K=1, N=N, aghq=3,
    aghq_control=(n_adapt=30, multistart=false))
probabilities = predict(fit, Y) # probabilities, not expected counts
expected_counts = N .* probabilities
(actual=fit.integration.actual, nodes=fit.integration.k,
 converged=fit.converged, reason=fit.integration.reason)
```

The default Laplace binomial fit (`aghq=false`, logit, probit or cloglog link, `1 <= K <= 3`, no `X_lv`) gets the same
warning-only audit as the Poisson route above: one warning when the Laplace `loglik` is more than 2 units above the
9-node adaptive Gauss-Hermite value at the fitted parameters; the fit is unchanged. Near-separated binary data is the
typical trigger. Families without an existing quadrature marginal (NB2, Tweedie, ordinal, delta-Gamma, Gaussian and the
other Laplace fitters) are not audited.

Masks, observed trial counts and offsets are retained. Intervals require the
original observed data and use the final frozen-node objective. For changed
responses or new sites, supply trials and offsets explicitly if the training
model used nonunit trials or nonzero offsets. Finite trial/offset inputs at
masked cells still define predictions and simulation there; invalid masked
trial placeholders cannot define a simulation until valid trials are supplied.

Inspect nonconvergence before interpreting coefficients or intervals. The
original five-node binomial comparison fails convergence in both engines and
has an absolute log-likelihood difference of about 0.00894 (required ≤0.001).
Higher-node diagnostics do not replace that comparison. This is experimental:
it does not establish R parity or validated interval coverage.

### Gaussian integration metadata

`fit_gaussian_gllvm(...; aghq=3)` retains `GllvmFit` and its parameter layout.
The optional `integration` field distinguishes actual quadrature from exact
Gaussian/Laplace fallback and retains node counts, controls, starting vectors,
convergence, caches and observed-input identity. Default `aghq=false` leaves
legacy fitting unchanged. `X=nothing` remains zero mean, and `β_fixed` retains
fixed-zero coefficients. `mask`/missing responses and offsets are supported on
the ordinary loadings-only route. Omitting `mask` when `Y` contains `missing`
derives the mask and logs that once. `Y` must already allow `missing` (for
example `Matrix{Union{Missing,T}}(Y)`, or `allowmissing(Y)` via Missings.jl);
a plain `Matrix{Float64}` cannot be assigned `missing` in Base Julia. See
[Response families](response-families.md) (Gaussian — `Normal()`) for the full workflow.

`getLV`, `predict`, `residuals`, `simulate`, `confint`, `profile_ci` and
`bootstrap_ci` use recorded data and estimator identity. Gaussian `vcov` for a
recorded fit returns the full working-parameter covariance, not only its diagonal;
`confint` transforms residual-SD estimates/bounds to the natural scale while
standard errors remain on the working scale. `bootstrap_ci` returns the same
residual-SD terms on the natural scale (estimate and percentile bounds), with its
`replicates` kept on the working scale. Failed and non-converged bootstrap attempts
are excluded from the bounds and remain visible (`converged`, `n_used`, `n_dropped`).
This is an
experimental option, not a complete R-parity or calibrated-inference claim.
