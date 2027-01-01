module GLLVModels

# Soft source-level migration aid: users who have already loaded GLLVModels
# can qualify the former module name while moving calls to GLLVModels. A
# renamed Julia package cannot keep `using GLLVM` alive because package
# resolution happens before this module is loaded.
const GLLVM = GLLVModels

using LinearAlgebra, Optim, ForwardDiff, Random, SparseArrays, Statistics, SHA
using SpecialFunctions: digamma, trigamma, besselk, gamma, loggamma, beta_inc
import StatsModels: coef, vcov, nobs, dof, loglikelihood, aic, bic, coeftable, stderror, confint, predict, residuals, fitted, StatsAPI, deviance
import Tables
# Import Distributions without `Multinomial` so the Identity marker
# `GLLVModels.Multinomial` (unordered categorical, twin fid 16) can bind.
# `Distributions.Multinomial` is the count-vector law — still available qualified.
import Distributions
using Distributions: Distribution, Univariate, Discrete, Continuous,
    Poisson, Binomial, Normal, Gamma, Exponential, Beta,
    NegativeBinomial, LogNormal, TDist, Categorical, Bernoulli, Geometric,
    Chisq, cdf, pdf, logpdf, logcdf, quantile, ccdf

# Core
include("fit_verdict.jl")            # _fit_verdict: never report a failure sentinel as a loglik
include("optimizer_selection.jl")     # direct outer optimizer choices and immutable fit receipts
include("packing.jl")
include("lowrank_cholesky.jl")          # used by likelihood
include("likelihood.jl")
include("symmetric_admission.jl")          # tolerance-based symmetry gates (#722)
include("source_covariance.jl")          # internal Gaussian additive source reference evaluator
include("source_fit.jl")                 # local candidate: fixed Gaussian source covariances
include("grouped_gaussian.jl")           # internal shared/crossed sparse Gaussian factor kernel
include("ppca_init.jl")                  # used by fit (warm-start)
include("em_fa.jl")                      # alternative EM solver
include("na_input.jl")                   # typed ArgumentError for missing / NaN in Y on Gaussian fitters that have no mask
include("profile.jl")                    # σ_eps profile-out (used by fit)
include("fixed_coefficients.jl")         # zero masks for fixed-effect coefficients
include("prior_table.jl")                # explicit adapter for supported coefficient/loading prior rows
include("fixed_effect_priors.jl")        # fixed_effect_priors + gllvmTMBcontrol prior fields
include("phy_unique_modes.jl")           # mode search for the has_phy_unique scales (used by fit)
include("fit.jl")
include("gaussian_fit_verdict.jl")       # Gaussian fits at a limit: verdict and accessors (#1163, #1284)
include("ridge_path.jl")
include("reml.jl")                       # REML for the Gaussian path (restricted ML)
include("aireml.jl")          # AI-REML search, the default of fit_gaussian_reml
include("gaussian_reml_general.jl") # general Gaussian REML: value, gradient, identifiability
include("gaussian_reml_engine.jl")  # AI-REML search for the general Gaussian REML model
include("gaussian_reml_models.jl")  # reml = true for the Gaussian fitters with several variance components
include("random_effects.jl")             # RE foundation — grouping-factor coding
include("fit_random_effects.jl")         # Gaussian grouped random slopes (random regression)
include("per_trait_random_slope.jl")      # per-trait diagonal Gaussian random slopes (diag_B_slope)
include("twolevel.jl")                    # Gaussian two-level (between/within-individual) reduced-rank decomposition
include("unit_latent_unique.jl")         # replicated unit-tier Gaussian latent(unit, unique=TRUE)
include("simulate.jl")
include("families/gaussian_pervar.jl")   # Gaussian with per-species variance (gllvmTMB heteroscedastic default)
include("miss_control.jl")              # miss_control / impute_model: gllvmTMB missing-predictor front end
include("missing_predictor_fiml.jl")     # fit_gaussian_mi_fiml: closed-form FIML for a missing site-level predictor (mi() axis)
include("missing_predictor_phylo.jl")    # fit_gaussian_mi_phylo: phylo missing-predictor FIML (mi() axis, Phase 3)
include("structured_cov.jl")             # spatial_cov, relatedness_cov builders
include("meta_v.jl")                     # block_V / meta_V known sampling covariance (experimental)
include("meta_v_fit.jl")                 # internal Gaussian ML for sigma^2 I + known V (not exported)
include("meta_v_extra.jl")               # internal Poisson Laplace known-V and exact-pair sigma=0 (not exported)
include("meta_v_latent.jl")              # internal Gaussian ML for latent(d) + known V (not exported)
include("pedigree.jl")                   # pedigree_to_A / pedigree_to_Ainv_sparse (gllvmTMB twins)
include("cross_kernel.jl")               # make_cross_kernel: cross-lineage coevolution kernel K* (PGLLVM two-lineage, C0)
include("extract_gamma.jl")              # extract_Gamma: cross-lineage coevolution estimand Γ = Λ_phy Λ_phyᵀ block
include("coevolution_kronecker.jl")      # fit_coevolution_gaussian: faithful matrix-normal coevolution (Kronecker), recovers Γ
include("coevolution_blockna.jl")        # fit_coevolution_blockna: block-NA coevolution (host/partner each measure own traits)
include("spde.jl")                        # SPDE / Matérn-GMRF FEM spatial field (shared-ready with DRM.jl)
include("spde_mesh.jl")                   # SPDE grid auto-mesher
include("spde_delaunay.jl")               # SPDE Delaunay triangulation (Bowyer–Watson)
include("spde_mesh_r_api.jl")             # make_mesh / get_crs / add_utm_columns (R parity)
include("spde_fit.jl")                    # Gaussian SPDE spatial-field model + ML fit

# Sparse phylogenetic path (evaluation-only — see docstring for AD limitation)
include("sparse_phy.jl")
include("phylo_precision.jl")        # PrecisionPhy: R-convention sparse precision consumer (phylo transport S1)
include("precision_fit_admission.jl") # Validate and snapshot precision once at each fitting boundary.
include("precision_multivariate.jl") # internal Destination B multivariate precision kernel
include("likelihood_sparse_phy.jl")
include("sparse_phy_grad.jl")            # analytic gradient + SparsePhyState (self-includes takahashi_selinv.jl)
include("node_gradient.jl")              # O(p) node-frame gradient + per-species BLUPs (Phase 1.1)
include("fit_phylo.jl")                  # O(p) single-trait phylogenetic Gaussian fitter (Phase 1.4)
include("phylo_contrasts.jl")            # Felsenstein independent contrasts (AD-friendly)
include("likelihood_contrasts.jl")       # Gaussian marginal log-lik on contrast scale
include("edge_incidence.jl")             # Edge-node incidence sparse representation (Bolker phylog.rmd)
include("likelihood_edge_incidence.jl")  # Gaussian marginal log-lik via edge-node incidence
include("phylo_branch_re.jl")            # Single-variance branch random-effects model
include("phylo_unique_safeguards.jl")    # σ_phy origin stall in the EM fitters (#1179)
include("em_phylo.jl")                   # Gradient-free EM for Gaussian phylogenetic GLLVM
include("em_squarem.jl")                 # SQUAREM acceleration for phylogenetic EM
include("relaxed_clock.jl")              # Relaxed-clock per-branch evolution rates

# Response families (Phase 3): Distributions types as markers + link functions
include("families/links.jl")
include("families/laplace.jl")           # generic family-dispatched Laplace marginal core
include("families/response_support.jl")  # response-domain checks shared by the Laplace fitters (#730)
include("families/aghq_grid.jl")         # Stage-1a/1b live-pin AGHQ grid + Liu–Pierce site (not a public knob)
include("families/aghq_outer.jl")        # Internal unpenalized outer adaptation; public fit wiring pending
include("families/aghq_fit_info.jl")
include("families/binomial.jl")          # Binomial family pieces + fit (Phase 3)
include("families/aghq_gaussian.jl")
include("families/aghq_gaussian_fit.jl")
include("gaussian_intercept.jl")             # per-trait intercepts for fit_gllvm(...; family = Normal())
include("families/aghq_binomial.jl")      # Checked normalized three-link binomial adapter
include("families/poisson.jl")           # Poisson family pieces (Phase 3)
include("families/aghq_poisson.jl")      # Internal checked-mode Poisson AGHQ adapter
include("families/aghq_poisson_fit.jl")
include("families/aghq_binomial_gradient.jl")
include("families/aghq_binomial_fit.jl")
include("families/truncated_poisson.jl") # Zero-truncated Poisson (twin fid 10)
include("families/censored_poisson.jl") # Right-censored Poisson (twin fid 21)
include("families/truncated_nbinom2.jl") # Zero-truncated NB2 (twin fid 11; shared-r Arc1 + per-trait Arc1b)
include("families/negbin.jl")            # Negative-binomial (NB2) family pieces (Phase 3)
include("families/gp1.jl")               # Generalized-Poisson type-1 (GP-1, signed dispersion) — issue #104
include("families/negbin1.jl")           # Negative-binomial type-1 (NB1, linear variance)
include("families/truncated_nbinom1.jl")  # Zero-truncated NB1 (R constructor truncated_nbinom1(); shared-φ slice)
include("families/beta.jl")              # Beta family pieces (Phase 3)
include("families/ordinal.jl")           # Ordinal (cumulative-logit) family pieces (Phase 3)
include("families/gamma.jl")             # Gamma (positive continuous) family pieces (Phase 3)
include("families/tweedie.jl")           # Tweedie (compound Poisson–Gamma, 1<p<2) — biomass/abundance with zeros
include("families/grouped_dispersion.jl") # Grouped / species-specific dispersion (disp.group)
include("families/aghq_nb2.jl")          # NB2 (per-trait / grouped r) AGHQ problem + fitter
include("families/aghq_ordinal.jl")      # Ordinal (cumulative logit/probit) AGHQ problem + fitter
include("families/aghq_tweedie.jl")      # Tweedie (per-group phi, fixed/shared/per-trait power) AGHQ problem + fitter
include("families/exponential.jl")       # Exponential (positive continuous, no dispersion) — Gamma(α=1)
include("families/studentt.jl")          # Student-t (heavy-tailed continuous, fixed ν) family pieces
include("families/lognormal.jl")         # one-part lognormal (twin fid 3)
include("families/gengamma.jl")          # generalised gamma, Prentice mean parameterisation (experimental)
include("families/multinomial.jl")       # unordered categorical FE softmax (twin fid 16; v1 no LV)
include("families/multinomial_latent.jl") # EXPERIMENTAL d=1 Laplace categorical (twin latent())
include("families/twopart.jl")           # Two-part substrate + Delta-lognormal / Delta-Gamma / Hurdle (Phase 3)
include("families/aghq_delta_gamma.jl")  # Delta-Gamma (shared latent, per-trait alpha) AGHQ problem + fitter
include("families/beta_hurdle.jl")       # Beta-hurdle (Bernoulli × Beta) two-part family
include("families/beta_binomial.jl")     # Beta-binomial (overdispersed binomial) — twin fid 8
include("families/com_poisson.jl")        # Conway–Maxwell–Poisson (under/overdispersed counts) — beyond gllvmTMB
include("families/ordered_beta.jl")       # ordered-beta (must precede fit_gllvm)
include("families/fit_gllvm.jl")         # unified fit_gllvm(Y; family) dispatcher
include("families/zi_twin.jl")           # gllvmTMB zi_poisson/zi_nbinom2/zi_binomial twins (R semantics)
include("none_dep.jl")                    # none × dep matrix fitter (K = p; no formula sugar)
include("unit_tier_gaussian.jl")         # replicated unit-tier dep / indep Gaussian
include("phylo_dep.jl")                   # phylo × dep matrix fitter (K_phy = p; no formula sugar)
include("animal_dep.jl")                  # animal × dep matrix fitter (K_phy = p; no formula sugar)
include("animal_latent.jl")               # animal × latent matrix fitter (K_phy = d; no formula sugar)
include("spatial_dep.jl")                 # spatial × dep Arc 0 fail-loud admission (no mesh/SPDE yet)
include("kernel_indep.jl")                # kernel × indep Gaussian wrapper (SourceCovariance :indep)
include("kernel_dep.jl")                  # kernel × dep Gaussian wrapper (SourceCovariance :dep)
include("kernel_latent.jl")               # kernel × latent Gaussian wrapper (SourceCovariance :latent)
include("laplace_grad.jl")               # exact (AD + implicit-step) Poisson Laplace gradient (issue #65)
include("grouped_laplace.jl")            # internal global grouped non-Gaussian objective
include("missing_predictor_poisson.jl")  # non-Gaussian missing predictor (mi Phase 5a): Poisson augmented-Laplace FIML
include("missing_predictor_discrete.jl")  # one missing discrete (categorical / cumulative-logit) predictor, exact K-state sum (mi() Phase 5b/5c)
include("missing_predictor_multi.jl")    # multiple missing predictors, jointly integrated (mi() vector axis, Track T3)
include("families/covariates.jl")        # fixed-effect covariates (Xβ) for the Laplace families
include("families/species_covariates.jl") # species-specific covariate coefficients (XB) for the Laplace families
include("families/constrained_ordination.jl") # constrained ordination (RRR of latent vars on env predictors)
include("families/rrr.jl")                # reduced-rank regression (num.RR) — deterministic constrained ordination
include("families/quadratic.jl")          # quadratic-response GLLVM (species optima/tolerances)
include("families/fourthcorner.jl")       # fourth-corner trait–environment interaction for the Laplace families
include("families/row_effects.jl")        # community row effects (per-site intercepts) for the Laplace families
include("families/row_random.jl")          # random row effects (ρ_s ~ N(0,σ_row²), gllvmTMB row.eff="random")
include("families/row_residuals.jl")       # residuals for RowEffectFit and RowRandomFit (#1149); its helpers (_ds_z, postfit.jl) resolve at call time.
include("families/random_slopes.jl")       # non-Gaussian grouped random slopes (Poisson; per-group Laplace super-site)
include("families/variational.jl")       # Gaussian-variational (VA/ELBO) marginal — Poisson (increment 1) + GH helper
include("families/variational_binomial.jl") # VA/ELBO marginal — Binomial/Bernoulli (Gauss–Hermite)
include("families/variational_negbin.jl") # VA/ELBO marginal — Negative Binomial (Gauss–Hermite)
include("families/variational_gamma.jl") # VA/ELBO marginal — Gamma (closed form)
include("families/variational_beta.jl")  # VA/ELBO marginal — Beta (Gauss–Hermite)
include("families/variational_dgamma.jl") # VA/ELBO marginal — Delta-Gamma two-part (closed form)
include("families/variational_exponential.jl") # VA/ELBO marginal — Exponential (closed form, Gamma α=1)

# SPDE/Matérn-GMRF field as a latent variable inside a non-Gaussian GLLVM
# (joint Laplace over the spatial GMRF). Depends on the SPDE FEM machinery
# (src/spde.jl) and the family Laplace pieces above.
include("spde_latent.jl")
include("spatial_latent.jl")            # spatial_latent(): R formula term → fit_spde_latent_gllvm
include("spatial_modes.jl")              # spatial_indep / spatial_scalar / spatial_dep
include("spde_latent_postfit.jl")
include("phylo_glm.jl")                   # phylogenetic GLLVM for non-Gaussian families (issue #61, working fit)
include("phylo_poisson_xlv.jl")           # internal S1 proof: phylo + Poisson + predictor-informed LV
include("phylo_binomial_xlv.jl")          # internal S1 proof: phylo + Binomial + predictor-informed LV
include("phylo_nb_xlv.jl")                # internal S1 proof: phylo + NB2 + predictor-informed LV
include("phylo_gamma_xlv.jl")             # internal S1 proof: phylo + Gamma + predictor-informed LV
include("phylo_beta_xlv.jl")              # internal S1 proof: phylo + Beta + predictor-informed LV
include("phylo_ordinal_xlv.jl")           # internal S1 proof: phylo + shared-cutpoint Ordinal + predictor-informed LV
include("coevolution_glm.jl")             # cross-family (non-Gaussian) cross-lineage coevolution (Track T4): K* through a dense Laplace

# Post-fit API (ordination, predict, residuals, summary)
include("postfit.jl")
include("lv_targets.jl")                # internal eta-scale realised LV targets
include("ordination.jl")                  # ordination output (site scores + species loadings, canonical rotation)
include("extract_latent_scores.jl")       # gllvmTMB extract_latent_scores() twin (P1 9539352f6, .default/.gllvmTMB_multi only)
include("model_selection.jl")             # select_lv: latent-dimension selection by AIC/BIC
include("poisson_rank_sources.jl")        # complete-data structured Laplace rank fits
include("structured_mixed_rank.jl")     # Gaussian–Poisson conditioning for rank fits
include("structured_masked_gaussian_rank.jl")
include("structured_rank_selection.jl")  # select_lv for named covariance sources
include("model_comparison.jl")            # gllvm_anova: nested-model LRT comparison (gllvmTMB anova.gllvmTMB_multi twin)
include("cv.jl")                          # cv_gllvm: K-fold cross-validation engine
include("simulate_fit.jl")               # simulate(fit, …) for the non-Gaussian families
include("ordination_uncertainty.jl")      # per-site latent-score uncertainty (conditional bootstrap of scores)

# Confidence intervals
include("confint.jl")                    # Wald
include("confint_profile.jl")            # profile likelihood
include("calibrated_set.jl")              # experimental fixed-rank Gaussian set
export calibrated_confset
include("loading_profile_confirmatory_internal.jl")  # D3 confirmatory pins (not exported)
include("confirmatory_lambda.jl")        # confirmatory_lambda / suggest_lambda_constraint(s)
include("confint_bootstrap.jl")          # parametric bootstrap
include("confint_derived.jl")            # derived quantities (Σ_y, communality, ...)
include("loading_profile_confirmatory.jl") # D3 Stage 1 confirmatory loading_profile export
include("flag_unreliable_loadings.jl")    # flag_unreliable_loadings: gllvmTMB twin on confirmatory fits
include("confint_derived_wald.jl")       # transformed-Wald CIs for bounded derived quantities
# Cross-family latent-scale link-implicit residual table + non-Gaussian
# sigma_y_site/communality/correlation extractors. After postfit.jl (needs the
# family fit structs + predict) and confint_derived.jl (the Gaussian generics it
# adds methods to). Additive: the ::GllvmFit methods are unchanged.
include("link_residual.jl")
include("extractors.jl")                # extract_*/get* post-fit extractor family (core070 Cluster 1)
include("plot_data.jl")                # plot_Sigma_table / plot_Sigma_heatmap / plot_correlations: plot-ready data twins of gllvmTMB (no plotting dependency). AFTER extractors.jl (extract_Sigma, extract_correlations).
include("families/nb_grouped_postfit.jl") # predict/fitted/residuals/getResidualCor for NBGroupedFit + NBGroupedCovFit (#555). AFTER extractors.jl (getResidualCor, _canonical_level) and link_residual.jl (_latent_correlation).
include("families/grouped_cov_postfit.jl") # predict/fitted for Beta/Gamma/Ordinal grouped cov fits (#1529).
include("families/beta_binomial_postfit.jl") # residuals for the beta-binomial fits (#1149). AFTER nb_grouped_postfit.jl (_nb_grouped_check_residual_type) and postfit.jl (_ds_z).
include("re_sd.jl")                      # latent_score_sd (renamed from getREsd): TMB-sdreport-style conditional-on-θ̂ random-effect SDs (core070 E-cluster)
include("families/mixed.jl")             # mixed-family GLLVM (cross-family VCV): fit_mixed_gllvm + MixedFamilyFit. AFTER link_residual + the family fitters so all dispatch targets exist.
include("families/mixed_residuals.jl")   # residuals for MixedFamilyFit (#1149); its helpers (_ds_z, postfit.jl) resolve at call time.
include("families/isdm_sources.jl")      # iSDM: isdm_source()/isdm_sources() declarations (gllvmTMB P1 twin)
include("families/isdm_formula.jl")      # iSDM: quoted-formula reader (offset, zero or one latent())
include("families/isdm_table.jl")        # iSDM: long-table assembly and contract refusals
include("families/isdm_laplace.jl")      # iSDM: per-cell long-row Laplace kernel, cloglog tail copy
include("families/isdm_grad.jl")         # iSDM: one-step implicit gradient
include("families/isdm_fit.jl")          # iSDM: fit_isdm_gllvm + IsdmFit
include("families/isdm_predict.jl")      # iSDM: predict / fitted
include("boundary_inference.jl")         # χ̄² boundary LRT + boundary-aware profile CI for variance components
include("confint_family.jl")             # Wald / profile / bootstrap CIs for non-Gaussian families
include("marginal_target_intervals.jl")  # internal marginal intervals for grouped/precision candidates
include("grouped_fit.jl")               # internal joint grouped Gaussian fit and intervals
include("precision_multivariate_fit.jl") # internal multivariate phylogenetic fit and intervals
include("grouped_nongaussian_fit.jl")   # internal five-family joint grouping extension
include("destination_b_postfit.jl")     # explicit population-only Gaussian postfit routes
include("phylo_latent_precision.jl")    # observation/tip labels on PrecisionMultivariateFit
include("phylo_latent.jl")              # fit_phylo_latent_gllvm: twin of R's bare Gaussian phylo_latent()
include("phylo_latent_poisson.jl")      # fit_phylo_latent_poisson_gllvm: multi-trait Poisson phylo_latent (Laplace)
include("phylo_latent_postfit.jl")      # extract_phylo_signal for the phylo_latent twin
include("deprecated_aliases.jl")        # VP, phylo_rr, gr, spde markers (parity; gr/spde/VP unexported)
include("grouped_nongaussian_postfit.jl") # conditional means at zero random effects
include("destination_b_fixed_effects.jl") # full observed-marginal fixed-effect covariance
include("grouped_profile_foundation.jl") # exact-zero evaluator and numerical rank gates
include("grouped_profile_refit.jl") # retained, stationary constrained nuisance refits
include("grouped_profile_inversion.jl") # failure-safe callback-only LR bracket inversion
include("grouped_profile_interval.jl") # private actual-refit profile endpoints
include("joint_phylo_grouped_gaussian.jl") # one joint Gaussian marginal, evaluation only
include("joint_covariance_identification.jl") # actual covariance tangent aliases
include("joint_phylo_grouped_fit.jl") # private joint optimizer and marginal intervals
include("joint_phylo_grouped_postfit.jl") # explicit population mean and source-labelled extraction
include("population_predict_gate.jl")    # ArgumentError when predict(fit, design) is unsupported
include("bootstrap_sigma_r.jl")        # bootstrap_Sigma_r: pinned-R bootstrap_Sigma behaviour driver. AFTER extractors.jl, confint_derived.jl, twolevel.jl, precision_multivariate_fit.jl + destination_b_postfit.jl (PrecisionMultivariateFit tier :phy) and joint_phylo_grouped_fit.jl + joint_phylo_grouped_postfit.jl + joint_covariance_identification.jl (JointPhyloGroupedGaussianFit tier :phy).
include("diagnostics.jl")                # check_gllvmTMB / gllvmTMB_diagnose / predictive_check / sanity_multi / compare_* / confint_inspect (core070 diagnostics/compare cluster)
include("screen.jl")                     # screen_gllvmtmb / screen_control / screen_table (pre-fit binomial screen)
include("formula_names.jl")              # coefficient and species names of formula fits (#1189)
include("summary_table.jl")              # coef_table: tidy Wald inference table
include("postfit_tables.jl")             # final missing-surface cluster (core070 §1): deviance, cross-rho profiles,
                                          # predict_cross_covariance, predict_missing, rotate_loadings, tidy, summary, imputed
include("temporal.jl")                   # temporal source: constructors, pre-pass, unit/unit_obs composition, TemporalContractError (gllvmTMB P1 port)
include("temporal_likelihood.jl")        # exact Gaussian marginal NLL, K_blockdiag ⊗ Sigma_T (+ unit/unit_obs blocks) + sigma_eps² I
include("temporal_fit.jl")               # fit_temporal_gllvm / TemporalGaussianFit (separate door; no formula.jl hook)
include("temporal_methods.jl")           # extract_temporal and the temporal helper routes
include("formula.jl")                    # @formula front-end (v1: fixed effects → engine)
include("column_coef.jl")                # column_coef / phylo_coef / animal_coef / kernel_coef / spatial_coef
include("gaussian_reml_terms.jl")        # reml = true for groupings, per-trait slopes and column coefficients, sources
include("gaussian_reml_phylo.jl")        # reml = true with a tree, pedigree or precision between the columns
include("gaussian_reml_profile.jl")      # REML with one estimated number in the relatedness: range, AR1, OU
include("gaussian_reml_relation.jl")     # reml = true for the spatial and temporal fitters
include("cross_lineage_extract.jl")      # extract_Gamma / extract_coevolution_modules / predict_cross_covariance on a GaussianSourcesFit kernel tier (gllvmTMB P1 orientation)
include("gllvm_tmb_wide.jl")             # gllvm_tmb_wide (not exported): Gaussian default of R's gllvmTMB_wide
include("bridge.jl")                      # R→Julia bridge_fit (JuliaCall flat contract); LAST
include("bridge_precision_multivariate.jl") # explicit multivariate precision bridge candidate

# Ordination naming: the implemented z_s ~ N(B'x_s, I) model (covariate-informed LV
# mean PLUS residual) is gllvm's *concurrent* ordination (num.lv.c). Expose the
# accurate name as an alias of the as-built `*_constrained` API.
"""
    fit_concurrent_gllvm(Y; family, X, K, kwargs...) -> ConstrainedOrdinationFit

Alias of [`fit_constrained_gllvm`](@ref) under gllvm's name for the model it fits: the
latent mean `z_s ~ N(B'x_s, I)` (a covariate-driven mean plus a residual) is gllvm's
concurrent ordination (`num.lv.c`). Same arguments and the same
[`ConstrainedOrdinationFit`](@ref) result.
"""
const fit_concurrent_gllvm = fit_constrained_gllvm

"""
    ConcurrentOrdinationFit

Alias of [`ConstrainedOrdinationFit`](@ref), the result type of
[`fit_concurrent_gllvm`](@ref) and [`fit_constrained_gllvm`](@ref).
"""
const ConcurrentOrdinationFit = ConstrainedOrdinationFit

# Public API
export OptimizerStage, OptimizerRecord, optimizer_info,
       make_cross_kernel, extract_Gamma, fit_coevolution_gaussian, fit_coevolution_blockna,
       fit_gaussian_mi_fiml, fit_gaussian_mi_phylo, phylo_signal_mi, fit_gllvm_mi, fit_gllvm_mi_multi,
       fit_mi_discrete_gllvm, MiDiscreteFit,
       miss_control, impute_model,
       spatial_cov, relatedness_cov, pedigree_to_A, pedigree_to_Ainv_sparse,
       block_V, meta_V, meta_known_V, MetaVTerm,
       spde_fem, spde_precision, spde_projector, matern_correlation,
       spde_mesh_grid, spde_mesh_delaunay,
       GllvmTMBMesh, make_mesh, get_crs, add_utm_columns,
       spde_gaussian_marginal_loglik, fit_spde_gaussian, SPDEGaussianFit,
       spde_latent_marginal_loglik, fit_spde_latent_gllvm, SPDELatentFit,
       spatial_latent, spatial_indep, spatial_scalar, spatial_dep, SPDEIndepFit,
       confint_spde_latent,
       confint_speciescov, confint_fourthcorner, confint_rrr, confint_constrained,
       confint_lv_effects,
       fit_gaussian_gllvm, GllvmModel, GllvmFit,
       SourceCovariance, auto_rank, fit_gaussian_sources, GaussianSourcesFit,
       GroupingTerm, GroupedGaussianFit, grouped_gaussian_intervals,
       grouped_gaussian_variance_profile,
       PrecisionMultivariateFit, precision_multivariate_intervals,
       JointPhyloGroupedGaussianFit, joint_phylo_grouped_intervals,
       GroupedNonGaussianFit, grouped_nongaussian_intervals,
       fit_gaussian_structured,
       gaussian_reml_loglik, fit_gaussian_reml, GaussianREMLFit, GaussianREMLModelFit,
       GaussianREMLTermsFit,
       fit_gaussian_random_slope, GaussianRandomSlopeFit, gaussian_grouped_intercept_loglik,
       fit_per_trait_random_slope_gaussian, PerTraitRandomSlopeFit,
       fit_twolevel_gaussian, TwoLevelFit, twolevel_marginal_loglik,
       fit_latent_unique_unit_gaussian, UnitLatentUniqueGaussianFit,
       unit_latent_unique_marginal_loglik,
       repeatability, communality_B, communality_W, correlation_B, correlation_W,
       repeatability_wald_ci, repeatability_bootstrap_ci, repeatability_ci,
       TwoLevelRepeatabilityProfileWithdrawn,
       fit_poisson_random_slope, PoissonRandomSlopeFit, random_slope_marginal_loglik_laplace,
       fit_gaussian_pervar_gllvm, GaussianPerVarFit, gaussian_pervar_marginal_loglik,
       fit_compoisson_gllvm, COMPoisson, COMPoissonFit, compoisson_marginal_loglik_laplace,
       compoisson_logpdf, compoisson_logz,
       confint, profile_ci, bootstrap_ci,
       transformed_wald_ci_derived, correlation_wald_ci, communality_wald_ci,
       icc_wald_ci, phylo_signal_wald_ci,
       standardized_loading_wald_ci, raw_loading_wald_ci, loading_ci, flag_unreliable_loadings,
       loading_profile_exploratory, loading_profile,
       confirmatory_lambda, suggest_lambda_constraint, suggest_lambda_constraints,
       profile_ci_total_variance, profile_ci_phylo_signal,
       slope_sd_ci, standard_errors,
       latent_score_sd, getREsd, bootstrap_Sigma, bootstrap_Sigma_r, BootstrapSigmaR, tmbprofile_wrapper, profile_targets, profile_curve_targets,
       profile_phylo_signal,
       ppca_init, em_fa, convergence_status, boundary_params, heywood_traits,
       sigma_y_site, communality, correlation, phylo_signal, link_residual,
       extract_Sigma, extract_Sigma_B, extract_Sigma_W, extract_Sigma_table, extract_loadings, extract_rotated_loadings,
       extract_communality, extract_correlations, extract_cross_correlations,
       extract_residual_cov, extract_residual_cor, getResidualCov, getResidualCor,
       extract_ordination, extract_cutpoints, extract_proportions, extract_residual_split, extract_phylo_signal,
       extract_repeatability, extract_ICC_site, extract_Omega,
       chibar2_pvalue, variance_lrt, profile_ci_variance,
       augmented_phy, AugmentedPhy, random_balanced_tree, sigma_phy_dense, make_phy,
       PrecisionPhy, precision_logdet_check,
       phylo_precision_payload, admit_phylo_precision_payload,
       gaussian_marginal_loglik_sparse_phy,
       node_grad, node_dσ_phy_only, NodePerSpecies, build_node_perspecies,
       grad_node_perspecies, node_blups,
       fit_phylo_gaussian, PhyloGaussianFit,
       phylo_glm_marginal_loglik, fit_phylo_glm, PhyloGLMFit,
       coevolution_glm_marginal_loglik, fit_coevolution_glm, CoevolutionGLMFit,
       coevolution_gamma,
       FelsensteinContrasts, felsenstein_contrast_matrix, felsenstein_contrasts,
       contrast_transform, gaussian_marginal_loglik_contrasts,
       EdgePhy, edge_phy, Q_times_x, sigma_phy_dense_edge, log_det_Q, solve_Q,
       gaussian_marginal_loglik_edge_phy,
       path_membership, simulate_branch_re, BranchRECache, branch_re_cache,
       branch_re_profile_negll, branch_blups, BranchREFit, fit_branch_re,
       fit_branch_re_dense, clade_edges, find_clade_root,
       welch_t, rank_sum_z, excess_kurtosis, qq_max_dev,
       AnBSparseSolver, build_AnB_sparse, solve_AnB, blup_phylo_sparse,
       EMPhyloFit, em_fit_phylo, fit_em_phylo, em_observed_information,
       em_fit_phylo_squarem, fit_phylo_squarem,
       edge_W_diag, Q_perbranch, simulate_relaxed_bm, estep_edge_moments,
       shrink_logrates, RelaxedClockFit, fit_relaxed_clock,
       spearman, shrinkage_factor, clade_detection,
       LogitLink, ProbitLink, CLogLogLink, IdentityLink, LogLink, InverseLink,
       fit_mixed_gllvm, MixedFamilyFit, mixed_marginal_loglik_laplace,
       fit_binomial_gllvm, BinomialFit, fit_poisson_gllvm, PoissonFit,
       TruncatedPoisson, fit_truncated_poisson_gllvm, TruncatedPoissonFit,
       truncated_poisson_marginal_loglik_laplace,
       CensoredPoisson, fit_censored_poisson_gllvm, CensoredPoissonFit,
       TruncatedNegBin2, fit_truncated_nbinom2_gllvm, TruncatedNegBin2Fit,
       truncated_nbinom2_marginal_loglik_laplace,
       fit_truncated_nbinom2_gllvm_pertrait, TruncatedNegBin2PerTraitFit,
       truncated_nbinom2_pertrait_marginal_loglik_laplace,
       poisson_laplace_grad, binomial_laplace_grad, nb_laplace_grad,
       gamma_laplace_grad, beta_laplace_grad,
       fit_nb_gllvm, NBFit, fit_beta_gllvm, BetaFit,
       GeneralizedPoisson1, fit_gp1_gllvm, GP1Fit, gp1_marginal_loglik_laplace,
       NB1, fit_nb1_gllvm, NB1Fit, nb1_marginal_loglik_laplace,
       fit_nb_gllvm_grouped, NBGroupedFit, nb_grouped_marginal_loglik_laplace,
       fit_nb_gllvm_grouped_cov, NBGroupedCovFit,
       fit_beta_gllvm_grouped, BetaGroupedFit, beta_grouped_marginal_loglik_laplace,
       fit_beta_gllvm_grouped_cov, BetaGroupedCovFit,
       fit_gamma_gllvm_grouped, GammaGroupedFit, gamma_grouped_marginal_loglik_laplace,
       fit_gamma_gllvm_grouped_cov, GammaGroupedCovFit,
       fit_nb1_gllvm_grouped, NB1GroupedFit, nb1_grouped_marginal_loglik_laplace,
       fit_nb1_gllvm_grouped_cov, NB1GroupedCovFit,
       fit_tweedie_gllvm_grouped, TweedieGroupedFit, TweediePerTraitPowerFit, tweedie_grouped_marginal_loglik_laplace,
       StudentTFamily, StudentT, fit_studentt_gllvm, StudentTFit, studentt_marginal_loglik_laplace,
       Lognormal, LognormalFit, fit_lognormal_gllvm,
       lognormal_marginal_loglik, lognormal_response_mean,
       gengamma, GenGamma, GenGammaFit, gengamma_logpdf,
       gengamma_independent_loglik, fit_gengamma_independent,
       Multinomial, MultinomialFit, fit_multinomial_gllvm,
       MultinomialLatentFit, fit_multinomial_gllvm_latent,
       multinomial_latent_marginal_loglik,
       Ordinal, ordinal_logit, OrdinalLogit, fit_ordinal_gllvm, OrdinalFit,
       fit_ordinal_gllvm_pertrait, OrdinalPerTraitFit,
       fit_ordinal_gllvm_pertrait_cov, OrdinalPerTraitCovFit,
       fit_gamma_gllvm, GammaFit,
       fit_exponential_gllvm, ExponentialFit, exponential_marginal_loglik_laplace,
       fit_tweedie_gllvm, TweedieFit, tweedie_marginal_loglik_laplace, tweedie_logpdf, tweedie_cdf,
       fit_delta_lognormal_gllvm, DeltaLogNormalFit, DeltaLogNormal,
       delta_lognormal_marginal_loglik_laplace,
       fit_hurdle_poisson_gllvm, HurdlePoissonFit, HurdlePoisson,
       hurdle_poisson_marginal_loglik_laplace,
       fit_hurdle_nb_gllvm, HurdleNBFit, HurdleNB,
       hurdle_nb_marginal_loglik_laplace,
       fit_delta_gamma_gllvm, DeltaGammaFit, DeltaGamma,
       delta_gamma_marginal_loglik_laplace,
       fit_beta_hurdle_gllvm, BetaHurdleFit, BetaHurdle, beta_hurdle_marginal_loglik_laplace,
       observed_mask,
       fit_zip_gllvm, ZIPFit, zip_marginal_loglik_laplace, ZIPoisson,
       fit_zip_gllvm_cov, ZIPCovFit,
       fit_zinb_gllvm, ZINBFit, zinb_marginal_loglik_laplace, ZINegBin,
       fit_zinb_gllvm_cov, ZINBCovFit,
       fit_zib_gllvm, ZIBFit, fit_zib_gllvm_cov, ZIBCovFit, zib_marginal_loglik_laplace, ZIB,
       zi_poisson, zi_nbinom2, zi_binomial, ZiPoisson, ZiNbinom2, ZiBinomial,
       fit_zi_gllvm, ZiFit, zi_marginal_loglik_laplace, ZI_LAPLACE_EIGMIN_FLOOR,
       fit_gllvm,
       fixed_effect_priors, FixedEffectPriorTable,
       gllvmTMBcontrol, GllvmTMBControl,
       fit_dep_gllvm,
       fit_indep_gllvm,
       unit_tier_gaussian_loglik,
       UnitTierGaussianFit,
       fit_phylo_dep_gllvm,
       fit_phylo_latent_gllvm,
       fit_phylo_latent_poisson_gllvm, PhyloLatentPoissonFit,
       fit_animal_dep_gllvm,
       fit_animal_latent_gllvm,
       fit_spatial_dep_gllvm,
       fit_kernel_indep_gllvm,
       fit_kernel_dep_gllvm,
       fit_kernel_latent_gllvm,
       fit_gllvm_cov, GllvmCovFit, gllvm, @formula,
       fit_gllvm_speciescov, GllvmSpeciesCovFit,
       fit_fourthcorner_gllvm, FourthCornerFit,
       fit_roweffect_gllvm, RowEffectFit,
       fit_row_random_gllvm, RowRandomFit, row_random_marginal_loglik_laplace, row_effects,
       fit_constrained_gllvm, ConstrainedOrdinationFit, constrained_marginal_loglik_laplace,
       fit_concurrent_gllvm, ConcurrentOrdinationFit,
       fit_rrr_gllvm, RRRFit, rrr_marginal_loglik,
       fit_quadratic_gllvm, QuadraticFit, quadratic_marginal_loglik_laplace,
       fit_ordered_beta_gllvm, OrderedBetaFit, OrderedBeta, ordered_beta_marginal_loglik_laplace,
       BetaBinom, fit_beta_binomial_gllvm, BetaBinomialFit, betabinomial_marginal_loglik_laplace,
       fit_beta_binomial_gllvm_grouped, BetaBinomialGroupedFit,
       betabinomial_grouped_marginal_loglik_laplace,
       fit_beta_binomial_gllvm_grouped_cov, BetaBinomialGroupedCovFit,
       beta_marginal_loglik_va, fit_beta_gllvm_va,
       delta_gamma_marginal_loglik_va, fit_delta_gamma_gllvm_va,
       poisson_marginal_loglik_va, fit_poisson_gllvm_va,
       binomial_marginal_loglik_va, nb_marginal_loglik_va,
       fit_binomial_gllvm_va, fit_nb_gllvm_va,
       gamma_marginal_loglik_va, fit_gamma_gllvm_va,
       exponential_marginal_loglik_va, fit_exponential_gllvm_va,
       getLV, getLoadings, rotation, ordination, ordiplot, ordination_uncertainty,
       plot_Sigma_table, plot_Sigma_heatmap, plot_correlations,
       extract_lv_effects, lv_effects, predict_spatial, extract_latent_scores,
       coef_table, GllvmCoefTable, select_lv, LVSelection,
       column_coef, phylo_coef, animal_coef, kernel_coef, spatial_coef,
       ColumnCoefTerm, ColumnCoefTable, GaussianColumnCoefFit, fit_gaussian_column_coef,
       gllvm_anova, GllvmAnovaTable,
       cv_gllvm, CVResult,
       StatsAPI, coef, vcov, nobs, dof, loglikelihood, stderror, coeftable,
       predict, fitted, residuals, aic, bic, simulate,
       bridge_fit, bridge_capabilities,
       gllvmTMB_check_consistency, gllvmTMB_diagnose, check_gllvmTMB,
       screen_control, screen_gllvmtmb, screen_gllvmTMB, screen_table,
       check_auto_residual, sanity_multi, fit_diagnostic_table, diagnostic_table,
       diagnose_kernel_separability, compare_fits_Sigma_table, compare_Sigma_table,
       compare_fits_dep_vs_two_psi, compare_dep_vs_two_psi,
       compare_fits_indep_vs_two_psi, compare_indep_vs_two_psi, compare_loadings,
       predictive_check, confint_inspect,
       deviance, profile_cross_rho_ci, predict_cross_covariance, predict_missing,
       simulate_unit_trait, simulate_site_trait, profile_cross_rho, rotate_loadings,
       extract_rotated_loadings_table, extract_coevolution_modules, imputed,
       tidy, GllvmSummary,
       temporal_indep, temporal_dep, temporal_latent, TemporalTerm, TemporalContractError,
       fit_temporal_gllvm, TemporalGaussianFit, extract_temporal, forecast_temporal,
       profile_temporal, bootstrap_temporal, compare_temporal, update,
       isdm_source, isdm_sources, IsdmSource, IsdmSources, isdm_table, IsdmTable,
       fit_isdm_gllvm, IsdmFit, isdm_marginal_loglik_laplace,
       phylo_rr, phylo_latent, phylo_indep,
       fit_phylo_latent_keyword, fit_gr_keyword,
       PhyloLatentKeyword, GrKeyword,
       ridge_path, GllvmRidgePath

end # module GLLVModels
