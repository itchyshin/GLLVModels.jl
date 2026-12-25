#!/usr/bin/env python3
"""make_rows.py -- writes rows.tsv (the catalogue). kind: fit (R+Julia run), export_check_jl (Julia export lookup), static_missing_jl, static_missing_r, not_run."""
R = []
def add(rid, fam, feat, kind, rc, jc, notes=""): R.append((rid, fam, feat, kind, rc, jc, notes))
F = "fit"
# ---- families (fit rows, both languages run) ----
fits = [
 ("fam_gaussian_identity","gaussian","latent d=1 identity","gllvmTMB(value~0+trait+latent(0+trait|site,d=1,unique=FALSE),family=gaussian())","fit_gllvm(Y;family=Normal(),K=1)",""),
 ("fam_gaussian_k2","gaussian","latent d=2","latent(...,d=2,unique=FALSE)","fit_gllvm(Y;family=Normal(),K=2)",""),
 ("fam_gaussian_missing_cells","gaussian","missing response cells (8% NA)","gllvmTMB(...) with NA rows dropped","fit_gllvm(Y0;family=Normal(),K=1,mask=mask)",""),
 ("fam_poisson_log","poisson","log link d=1","family=poisson()","fit_gllvm(Y;family=Poisson(),K=1)",""),
 ("fam_poisson_log_k2","poisson","log link d=2","family=poisson(), d=2","fit_gllvm(Y;family=Poisson(),K=2)",""),
 ("fam_binomial_logit","binomial","logit, Bernoulli","family=binomial('logit')","fit_gllvm(Y;family=Binomial(),link=LogitLink())",""),
 ("fam_binomial_probit","binomial","probit, Bernoulli","family=binomial('probit')","fit_gllvm(...;link=ProbitLink())",""),
 ("fam_binomial_cloglog","binomial","cloglog, Bernoulli","family=binomial('cloglog')","fit_gllvm(...;link=CLogLogLink())",""),
 ("fam_binomial_trials","binomial","logit, N=10 trials (weights)","family=binomial(), weights=N","fit_gllvm(Y;family=Binomial(),N=N)",""),
 ("fam_nbinom2","nbinom2","per-trait phi","nbinom2()","fit_gllvm(Y;family=NegativeBinomial(),disp_group=:species)","Julia default is a SHARED r; per-trait needs disp_group=:species"),
 ("fam_nbinom1","nbinom1","per-trait phi","nbinom1()","fit_gllvm(Y;family=NB1())",""),
 ("fam_beta_logit","Beta","logit, per-trait phi","Beta()","fit_gllvm(Y;family=GLLVModels.Beta())",""),
 ("fam_gamma_log","Gamma","log, per-trait shape","Gamma(link='log')","fit_gllvm(Y;family=Gamma(),disp_group=:species)","Julia default is a shared shape; per-trait needs disp_group=:species"),
 ("fam_lognormal","lognormal","closed form","lognormal()","fit_gllvm(Y;family=GLLVModels.Lognormal())",""),
 ("fam_student_fixed_df","student","fixed df=4, per-trait scale","student(df=4)","fit_gllvm(Y;family=StudentTFamily(4.0),disp_group=:species)",""),
 ("fam_student_est_df","student","estimated df, per-trait scale","student()","fit_gllvm(Y;family=StudentTFamily(),disp_group=:species)","known flat-likelihood case at large df"),
 ("fam_tweedie","tweedie","per-trait phi, conditional on power (pinned 1.5)","tweedie(p = 1.5)","fit_tweedie_gllvm_grouped(Y;power=1.5)",""),
 ("fam_ordinal_probit","ordinal_probit","per-trait cutpoints","ordinal_probit()","fit_ordinal_gllvm_pertrait(Y;link=ProbitLink())",""),
 ("fam_ordinal_logit","ordinal_logit","per-trait cutpoints","ordinal_logit()","fit_ordinal_gllvm_pertrait(Y;link=LogitLink())",""),
 ("fam_betabinomial","betabinomial","per-trait phi, N=10","betabinomial(), weights=N","fit_gllvm(Y;family=BetaBinom(),N=N)",""),
 ("fam_truncated_poisson","truncated_poisson","zero-truncated","truncated_poisson()","fit_gllvm(Y;family=TruncatedPoisson())",""),
 ("fam_truncated_nbinom2","truncated_nbinom2","zero-truncated NB2 per-trait","truncated_nbinom2()","fit_gllvm(Y;family=TruncatedNegBin2(),disp_group=:species)",""),
 ("fam_censored_poisson","censored_poisson","right-censored","cbind(y,cens)~..., censored_poisson()","fit_censored_poisson_gllvm(Y;censored=C)",""),
 ("fam_delta_gamma","delta_gamma","hurdle Bernoulli x Gamma","delta_gamma()","fit_delta_gamma_gllvm(Y;predictor=:shared,disp_group=:species)",""),
 ("fam_delta_lognormal","delta_lognormal","hurdle Bernoulli x lognormal","delta_lognormal()","fit_delta_lognormal_gllvm(Y;predictor=:shared,disp_group=:species)",""),
 ("fam_delta_beta","delta_beta","hurdle Bernoulli x Beta","delta_beta()","fit_beta_hurdle_gllvm(Y)","R refuses delta_beta in this version if error shown"),
 ("fam_zi_poisson","zi_poisson","zero-inflated Poisson","zi_poisson()","fit_zip_gllvm(Y)",""),
 ("fam_zi_nbinom2","zi_nbinom2","zero-inflated NB2","zi_nbinom2()","fit_zi_gllvm(Y;family=zi_nbinom2())",""),
 ("fam_zi_binomial","zi_binomial","zero-inflated binomial N=10","zi_binomial()","fit_zi_gllvm(Y;family=zi_binomial(),trials=N)",""),
  ("cov_gaussian_x","gaussian","shared covariate x1","~0+trait+x1+latent(...)","fit_gaussian_gllvm(Y;K=1,X=[trait dummies,x1])",""),
 ("cov_poisson_x","poisson","shared covariate x1","~0+trait+x1","fit_gllvm_cov(Y;family=Poisson(),X)",""),
 ("cov_binomial_x","binomial","shared covariate x1","~0+trait+x1","fit_gllvm_cov(Y;family=Binomial(),X)",""),
 ("cov_nbinom2_x","nbinom2","shared covariate x1","~0+trait+x1, nbinom2()","fit_nb_gllvm_grouped_cov(Y;X)",""),
 ("cov_ordinal_x","ordinal_probit","shared covariate x1","~0+trait+x1, ordinal_probit()","fit_ordinal_gllvm_pertrait_cov(Y;X)",""),
 ("cov_gaussian_pertrait_slope","gaussian","per-trait slopes (0+trait):x1","(0+trait):x1","(not attempted: no per-trait slope design wired in this driver)",""),
 ("cov_gaussian_weights","gaussian","likelihood weights","weights=","fit_gllvm(...;weights=)","R refuses logLik for non-unit weights"),
 ("cov_poisson_offset","poisson","offset(0.3*x1)","offset(off)","fit_gllvm(Y;offset=O)","R refuses offsets on gaussian traits, so Poisson is used"),
 ("str_repeatability_twolevel","gaussian","repeatability (two-level)","extract_repeatability()","repeatability(fit_twolevel_gaussian)",""),
 ("str_phylo_latent_d1","gaussian","phylo_latent d=1 (tree)","phylo_latent(species,d=1,tree=tree,unique=FALSE)","fit_phylo_latent_gllvm(Y,species;d=1,tree=newick)",""),
 ("str_phylo_latent_unique","gaussian","phylo_latent d=1 unique=TRUE","phylo_latent(...,unique=TRUE)","fit_phylo_latent_gllvm(...;unique=true)",""),
 ("str_phylo_indep","gaussian","phylo_indep","phylo_indep(0+trait|species,tree=tree)","fit_kernel_indep_gllvm(Y,vcv,groups)","Julia kernel_indep on the phylogenetic vcv"),
 ("str_phylo_dep","gaussian","phylo_dep","phylo_dep(0+trait|species,tree=tree)","fit_kernel_dep_gllvm(Y,vcv,groups)","Julia kernel_dep on the phylogenetic vcv; fit_phylo_dep_gllvm is a row-relatedness model"),
 ("str_phylo_latent_poisson","poisson","phylo_latent non-Gaussian","phylo_latent(...),family=poisson()","fit_phylo_latent_poisson_gllvm(Y,sp;d=1,tree) (GLLVModels.jl#1658)","numeric: logLik, intercepts and Sigma_phy = Lambda Lambda' (R part=shared; R driver uses tightened nlminb control)"),
 ("str_animal_latent","gaussian","animal_latent (pedigree A)","animal_latent(individual,d=1,pedigree=ped)","fit_kernel_latent_gllvm(Y,A,groups,1)","Julia fit_animal_latent_gllvm is a different (row-relatedness) model"),
 ("str_kernel_latent","gaussian","kernel_latent","kernel_latent(individual,K=A,d=1)","fit_kernel_latent_gllvm(Y,K,groups,1)",""),
 ("str_twolevel_gaussian","gaussian","between + within tiers (unique at both)","latent(unitf,d=1,unique=TRUE)+latent(obsf,d=1,unique=TRUE)","fit_twolevel_gaussian(Y,ind;K_B=1,K_W=1)","model difference (kept FAIL): R also estimates an observation-level sigma_eps (d.sigma_eps, boundary 8.4e-4; not identified apart from the within-tier unique variance) while Julia fit_twolevel_gaussian fixes it at 0; everything else agrees"),
 ("str_dep_unit_gaussian","gaussian","dep (unstructured) unit tier","dep(0+trait|unit)","fit_gllvm(Y;family=Normal(),grouping=[GroupingTerm(:unit;mode=:dep)],unit=ind)","numeric: Julia explicit-grouping Gaussian fit (one :unit term + one shared residual SD) matches R dep(0+trait|unit) + sigma_eps; compares ll, b.t, SB, d.sigma_eps"),
 ("str_indep_unit_gaussian","gaussian","indep unit tier","indep(0+trait|unit)","fit_gllvm(Y;family=Normal(),grouping=[GroupingTerm(:unit;mode=:indep)],unit=ind)","numeric: as str_dep_unit_gaussian with mode=:indep"),
 ("str_latent_unique_unit_gaussian","gaussian","latent + unique (Psi)","latent(...,unique=TRUE)","fit_gllvm(Y;family=Normal(),grouping=[GroupingTerm(:unit;mode=:latent,rank=1,unique=true)],unit=ind)","numeric: as str_dep_unit_gaussian with mode=:latent,rank=1,unique=true; Psi and sigma_eps are separated by the 4 replicates per unit"),
]
NOTRUN = set()
for f in fits: add(f[0], f[1], f[2], "not_run" if f[0] in NOTRUN else F, f[3], f[4], f[5])
# ---- documented R features with a Julia equivalent but no numeric driver run ----
NR = "feature exists in both; no numeric driver written within the job window"
feat = [
 ("ext_logLik_AIC_BIC","logLik/AIC/BIC/nobs/deviance","logLik(),AIC(),BIC(),nobs(),deviance()","loglikelihood(),aic(),bic(),nobs(),deviance()"),
 ("ext_coef_tidy","coef/tidy/summary","coef(),tidy(),summary()","coef(),tidy(),coeftable()"),
 ("ext_vcov","vcov","vcov(fit)","vcov(fit;y=Y)"),
 ("ext_standard_errors","standard_errors","standard_errors(fit)","standard_errors(fit,Y)"),
 ("ext_fitted","fitted","fitted(fit)","fitted(fit)"),
 ("ext_predict","predict","predict(fit,newdata)","predict(fit,...)"),
 ("ext_residuals","residuals","residuals(fit)","residuals(fit,Y)"),
 ("ext_simulate","simulate","simulate(fit,nsim)","simulate(fit,...)"),
 ("ext_update","update","update(fit)","update(fit)"),
 ("ext_confint_wald","confint wald","confint(fit,method='wald')","confint(fit,Y;method=:wald)"),
 ("ext_confint_profile","confint profile","confint(fit,method='profile')","confint(fit,Y;method=:profile)"),
 ("ext_confint_bootstrap","parametric bootstrap CI","confint(fit,method='bootstrap')","confint(...;method=:bootstrap)/bootstrap_ci"),
 ("ext_bootstrap_Sigma","bootstrap_Sigma","bootstrap_Sigma()","bootstrap_Sigma()"),
 ("ext_extract_Sigma","extract_Sigma","extract_Sigma()","extract_Sigma()"),
 ("ext_extract_Sigma_table","extract_Sigma_table","extract_Sigma_table()","extract_Sigma_table()"),
 ("ext_extract_communality","extract_communality","extract_communality()","extract_communality()/communality()"),
 ("ext_extract_correlations","extract_correlations","extract_correlations()","extract_correlations()"),
 ("ext_extract_cross_correlations","extract_cross_correlations","extract_cross_correlations()","extract_cross_correlations()"),
 ("ext_extract_residual_cov_cor","extract_residual_cov/cor, getResidualCov/Cor","extract_residual_cov()","extract_residual_cov()"),
 ("ext_extract_repeatability","extract_repeatability / ICC_site","extract_repeatability()","extract_repeatability()"),
 ("ext_extract_phylo_signal","extract_phylo_signal","extract_phylo_signal()","extract_phylo_signal()"),
 ("ext_extract_proportions","extract_proportions","extract_proportions()","extract_proportions()"),
 ("ext_extract_ordination_getLV","extract_ordination/getLV/getLoadings","extract_ordination(),getLV()","extract_ordination(),getLV()"),
 ("ext_extract_latent_scores","extract_latent_scores","extract_latent_scores()","extract_latent_scores()"),
 ("ext_ordination_uncertainty","ordination_uncertainty","ordination_uncertainty()","ordination_uncertainty()"),
 ("ext_extract_loadings","extract_loadings/getLoadings","extract_loadings()","extract_loadings()"),
 ("ext_extract_lv_effects","extract_lv_effects","extract_lv_effects()","extract_lv_effects()"),
 ("ext_getREsd","getREsd","getREsd()","getREsd()"),
 ("ext_extract_Omega","extract_Omega","extract_Omega()","extract_Omega()"),
 ("ext_extract_Gamma","extract_Gamma (coevolution)","extract_Gamma()","extract_Gamma()"),
 ("ext_extract_coevolution_modules","extract_coevolution_modules","extract_coevolution_modules()","extract_coevolution_modules()"),
 ("ext_predict_cross_covariance","predict_cross_covariance","predict_cross_covariance()","predict_cross_covariance()"),
 ("ext_extract_cutpoints","extract_cutpoints","extract_cutpoints()","extract_cutpoints()"),
 ("ext_extract_rotated_loadings_table","extract_rotated_loadings_table / rotate_loadings","rotate_loadings()","rotate_loadings()"),
 ("ext_loading_ci","loading_ci","loading_ci()","loading_ci()"),
 ("ext_loading_profile","loading_profile","loading_profile()","loading_profile()"),
 ("ext_flag_unreliable_loadings","flag_unreliable_loadings","flag_unreliable_loadings()","flag_unreliable_loadings()"),
 ("ext_slope_sd_ci","slope_sd_ci","slope_sd_ci()","slope_sd_ci()"),
 ("ext_select_lv","select_lv","select_lv()","select_lv()"),
 ("ext_anova_lrt","anova / variance_lrt / chibar2_pvalue","anova(),variance_lrt(),chibar2_pvalue()","gllvm_anova(),variance_lrt(),chibar2_pvalue()"),
 ("ext_profile_targets_tmbprofile","profile_targets / tmbprofile_wrapper","profile_targets(),tmbprofile_wrapper()","profile_targets(),tmbprofile_wrapper()"),
 ("ext_profile_phylo_signal","profile_phylo_signal / profile_ci_phylo_signal / profile_ci_total_variance","profile_ci_*()","profile_ci_*()"),
 ("ext_profile_cross_rho","profile_cross_rho(_ci)","profile_cross_rho()","profile_cross_rho()"),
 ("ext_diagnostics","gllvmTMB_diagnose / check_gllvmTMB / sanity_multi / gllvmTMB_check_consistency / check_auto_residual / diagnostic_table","gllvmTMB_diagnose()...","gllvmTMB_diagnose()..."),
 ("ext_predictive_check","predictive_check","predictive_check()","predictive_check()"),
 ("ext_confint_inspect","confint_inspect","confint_inspect()","confint_inspect()"),
 ("ext_compare_Sigma_table","compare_Sigma_table / compare_dep_vs_two_psi / compare_indep_vs_two_psi / compare_loadings","compare_*()","compare_*()"),
 ("ext_diagnose_kernel_separability","diagnose_kernel_separability","diagnose_kernel_separability()","diagnose_kernel_separability()"),
 ("ext_make_cross_kernel","make_cross_kernel","make_cross_kernel()","make_cross_kernel()"),
 ("ext_simulate_unit_trait","simulate_unit_trait / simulate_site_trait","simulate_unit_trait()","simulate_unit_trait()"),
 ("ext_predict_missing_imputed","predict_missing / imputed","predict_missing(),imputed()","predict_missing(),imputed()"),
 ("ext_temporal","temporal_indep/dep/latent, extract_temporal, forecast_temporal, profile_temporal, bootstrap_temporal, compare_temporal","temporal_*()","temporal_*(),fit_temporal_gllvm()"),
 ("ext_isdm","isdm_source / isdm_sources (integrated SDM)","isdm_source()","isdm_source(),fit_isdm_gllvm()"),
 ("ext_ordiplot","ordiplot","ordiplot()","ordiplot()"),
 ("ext_prior_table_probit","gllvmTMBcontrol(priors=) prior table, Binomial probit","gllvmTMBcontrol(priors=pt), binomial('probit')","fit_gllvm(Y;family=Binomial(),link=ProbitLink(),K=1,priors=pt)"),
 ("ext_prior_table_gaussian","gllvmTMBcontrol(priors=) prior table, Gaussian intercept-only","gllvmTMBcontrol(priors=pt), gaussian(), value~0+trait","fit_gllvm(Y;family=Normal(),K=0,priors=pt)"),
 ("ext_gllvm_julia_bridge","gllvm_julia_fit / engine='julia' bridge","gllvm_julia_fit(Y, family='poisson', num.lv=1)","fit_gllvm(Y;family=Poisson(),K=1)"),
]
BEH = ['ext_coef_tidy', 'ext_update', 'ext_extract_Sigma_table', 'ext_extract_residual_cov_cor', 'ext_extract_proportions', 'ext_extract_latent_scores', 'ext_ordination_uncertainty', 'ext_extract_loadings', 'ext_getREsd', 'ext_extract_rotated_loadings_table', 'ext_loading_ci', 'ext_flag_unreliable_loadings', 'ext_profile_targets_tmbprofile', 'ext_diagnostics', 'ext_confint_inspect', 'ext_select_lv', 'ext_extract_cutpoints', 'ext_extract_phylo_signal']
RUN = ['ext_logLik_AIC_BIC', 'ext_vcov', 'ext_standard_errors', 'ext_fitted', 'ext_predict', 'ext_residuals', 'ext_simulate', 'ext_confint_wald', 'ext_confint_profile', 'ext_extract_Sigma', 'ext_extract_correlations', 'ext_extract_communality', 'ext_extract_ordination_getLV', 'ext_anova_lrt']
WHY = {
 "ext_extract_cross_correlations": "NOT COMPARABLE: R extract_cross_correlations() needs a multinomial trait and returns a multiple-R of the nominal block against each partner trait; Julia has no multinomial family and returns a positional submatrix of the correlation matrix. Different estimands; needs a comparison rule (see DECISIONS.md)",
 "ext_extract_lv_effects": "needs a fit with latent-variable predictors (X_lv); not simulated",
 "ext_extract_Omega": "needs a multi-source (phylo+unit) fit; not simulated",
 "ext_extract_Gamma": "needs a coevolution / two-kernel fit; not simulated",
 "ext_extract_coevolution_modules": "needs a coevolution fit; not simulated",
 "ext_predict_cross_covariance": "NOT COMPARABLE: R predict_cross_covariance() takes a kernel_latent fit (traits = rows of Y, kernel over units); Julia predict_cross_covariance() has only a GllvmFit method, whose Lambda_phy is on the stacked-entity (animal/phylo Hadamard) orientation, and no method for the GaussianSourcesFit that fit_kernel_latent_gllvm returns. Different estimands, so no common fit exists; Gamma itself is compared in ext_extract_Gamma",
 "ext_loading_profile": "profile loading intervals need a confirmatory-lambda fit; not set up",
 "ext_slope_sd_ci": "NOT COMPARABLE: R slope_sd_ci() summarises per-trait random-slope SDs (diag_B_slope: one intercept and one slope SD per trait); Julia slope_sd_ci() is defined for GaussianRandomSlopeFit, whose group effect b_g ~ N(0, Sigma_b) is shared by all traits. Different models, so no common fit exists; needs a comparison rule (see DECISIONS.md)",
 "ext_profile_phylo_signal": "needs a phylogenetic fit with unique variance; not run (extract_phylo_signal is covered by ext_extract_phylo_signal)",
 "ext_profile_cross_rho": "needs a cross-lineage kernel fit; not simulated",
 "ext_compare_Sigma_table": "needs two comparable fits (dep vs two-psi); not set up",
 "ext_diagnose_kernel_separability": "NOT COMPARABLE: R takes two or more fixed kernel matrices and returns a Frobenius-style similarity; Julia takes a fit and returns the smallest principal angle between the B-tier and W-tier loading spaces (and says it is not identified for GllvmFit). Different estimands; needs a comparison rule (see DECISIONS.md)",
 "ext_make_cross_kernel": "pure helper that needs two trees/matrices; not set up",
 "ext_predict_missing_imputed": "needs a modelled-missing-predictor fit (impute_model); not simulated",
 "ext_temporal": "needs longitudinal data and temporal_* terms; fit_temporal_gllvm takes a different long-data interface, not wired",
 "ext_isdm": "needs multi-source presence/abundance data; not simulated",
 "ext_gllvm_julia_bridge": "requires JuliaCall inside R; the bridge is not exercised by this scorecard",
 "ext_extract_ordination_getLV": "",
}
NUM_NOTES = {
 "ext_coef_tidy": "numeric: compares trait intercepts b.t1..5 from coef() and SEs se.b.t1..5 from tidy()",
 "ext_extract_Sigma_table": "numeric: compares upper-triangle covariance entries S.i.j (i<=j) from extract_Sigma_table()",
 "ext_extract_residual_cov_cor": "numeric: compares upper-triangle covariance S.i.j and correlation R.i.j from extract_residual_cov/cor()",
 "ext_extract_proportions": "numeric: compares shared_unit proportions prop.shared.1..5 (Julia level=:total includes sigma_eps^2 to match R shared_unit/residual split; Julia default level=:unit returns 1.0)",
 "ext_extract_loadings": "numeric: compares rotation-invariant LL.i.j (Lambda Lambda', i<=j) from extract_loadings()",
 "ext_extract_latent_scores": "numeric: compares rotation-invariant ZL.u.j (u=1..3, j=1..5) from extract_latent_scores() and extract_loadings()",
 "ext_extract_rotated_loadings_table": "numeric: compares abs_loading AL.1..5, axis_variance axvar, and axis_share axshare from extract_rotated_loadings_table()",
 "ext_profile_targets_tmbprofile": "numeric: compares fixed-effect estimates b.t1..5, sigma_eps on the natural scale, and target count n.targets from profile_targets()",
 "ext_diagnostics": "numeric: compares pass.conv, pd.hessian, and rr_B_min_loading from gllvmTMB_diagnose()/sanity_multi()",
 "ext_select_lv": "numeric: compares logLik ll.K1..K2 and selected rank nsel under BIC (Julia passes criterion=:bic to match R log(p*n); default :bic_sites also selects K=1 here)",
 "ext_extract_cutpoints": "numeric: compares free ordinal-probit cutpoints cp.t.k (t=1..5, k=2..3) from extract_cutpoints()",
 "ext_confint_inspect": "numeric: compares Wald and profile bounds (wl/wu/pl/pu.b.t1..5) and disagreement flags (disagree.b.t1..5) from confint_inspect()",
}

NUM_NOTES.update({
 "ext_prior_table_probit": "numeric (MAP, prior-table route on GLLVModels.jl main): bin_probit, 0+trait+latent(d=1), prior table normal(0, 2) on the t1 intercept and student_t(0, 1.5, 4) on the t3 intercept (link scale); compares penalised logLik, intercepts, Lambda Lambda' (S.i.j) and the prior nll. Loading ridge, slopes and SEs not compared",
 "ext_prior_table_gaussian": "numeric (MAP, prior-table route on GLLVModels.jl main): gauss, intercept-only 0+trait (Julia K=0, the only Gaussian prior-table route on main), normal(0, 2) on the t1 intercept and gamma(0.8, 2) on residual_sd (natural SD); compares penalised logLik, intercepts, sigma_eps and the summed prior nll. Gaussian fits with latent axes are not covered (no Julia route on main)",
 "ext_confint_bootstrap": "R refuses: confint(method='bootstrap') on fixed effects stops with class gllvmTMB_fixef_bootstrap_not_implemented (gllvmTMB PR 2176, 23 Dec; older builds returned the Wald interval, gllvmTMB issue 2073). Julia confint(method=:bootstrap) is a real bootstrap: 10 seeds x 100 replicates, no R values to compare with",
 "ext_bootstrap_Sigma": "numeric, seed-averaged Monte Carlo (10 seeds x 40 replicates, k=4 MC SE): off-diagonal Sigma estimates est.i.j, flags that the percentile-CI centre is within k MC SE of the estimate (mc.ok.ctr) and the estimate lies inside the seed-averaged CI (in.ci), and the R-vs-Julia |z|<=k test on the seed-averaged CI centre and both bounds (mc.zok.*); the diagonal is skipped because R's latent-only Sigma excludes the observation variance that Julia sigma_y_site includes",
 "ext_predictive_check": "numeric, seed-averaged Monte Carlo (10 seeds x 200 replicates, k=4 MC SE): R predictive_check(type='stat_grouped', condition_on_RE=FALSE) vs Julia predictive_check; compares obs, th.cen, th.sd, flags that the replicate-mean centre/spread are within k MC SE of the fitted intercept and sqrt(Sigma_tt/n) (mc.ok.cen/sd), and the R-vs-Julia |z|<=k test on the seed-averaged centre and spread (mc.zok.*); R spread from the 2.5/97.5 percent quantiles",
 "ext_simulate_unit_trait": "numeric, seed-averaged Monte Carlo (30 seeds, 60 units x 3 obs x 3 traits, k=4 MC SE): fully specified two-tier truth; compares th.alpha, th.SB/SW.i.j, flags that the seed-averaged means, within-unit and between-unit covariances are within k MC SE of the truth (mc.ok.alpha/SB/SW), and the R-vs-Julia |z|<=k test on each seed-averaged quantity (mc.zok.*)",
 "ext_ordiplot": "numeric: ordiplot() has no random element, so one deterministic evaluation; compares rotation-invariant ZL.u.j = site scores x loadings (u=1..3, j=1..5) and the site count",
})
NUM_NOTES.update({
 "ext_extract_phylo_signal": "numeric: compares H2, C2_non, Psi and V_eta per trait from extract_phylo_signal() on a phylo_latent(d=1, unique=TRUE) fit (H2=1 by construction there; V_eta is the informative quantity)",
 "ext_make_cross_kernel": "numeric: compares every upper-triangle entry of K* = make_cross_kernel(A_H, A_P, W, rho) at rho=0.5 (K.i.j) and rho=-0.3 (Kn.i.j) on a 24+16 node fixture",
 "ext_extract_lv_effects": "numeric: compares trait-scale B_lv = Lambda alpha' (B_lv.t) and its Wald SE from extract_lv_effects(type=trait_effect) on a centred X_lv fit (Julia fit_gaussian_gllvm(X_lv=), zero mean; R latent(lv = ~ x1))",
 "ext_loading_ci": "numeric: compares Wald loading estimates, SEs and bounds (lc.est/se/lo/hi.t) of a confirmatory one-axis fit with trait 5 pinned to 0; signs oriented so trait 1 is positive (centred data: Julia confirmatory fits are zero-mean)",
 "ext_loading_profile": "numeric: compares the 7-point profile grid (pv.k) and delta_deviance (dd.k) for the trait-2 loading of the confirmatory fit; Julia grid_extent=3 (half-width in SEs) matches R grid_extent=6 (total width)",
 "ext_compare_Sigma_table": "numeric: Frobenius norm and max abs difference between the implied covariance of two Gaussian fits (R compare_Sigma_table(fit1, truth = Sigma(fit2), entries='all') vs Julia compare_fits_Sigma_table(fit1, fit2); Julia's compare_Sigma_table is a deprecated alias with the two-fit signature; R side adds sigma_eps^2 to the diagonal of both Sigma tables because R's unique=FALSE Sigma excludes the observation residual that Julia's sigma_y_site includes). compare_dep_vs_two_psi / compare_indep_vs_two_psi / compare_loadings are NOT covered (compare_loadings returns different summaries in R and Julia)",
 "ext_flag_unreliable_loadings": "numeric: compares estimate, Wald SE, bounds and the unreliable flag (null region +-0.5, widened from the default so trait 3 straddles it; -1 = NA for the pinned entry) per loading of the confirmatory one-axis fit (trait 5 pinned to 0; signs oriented so trait 1 is positive)",
 "ext_extract_Omega": "numeric: compares every upper-triangle entry of extract_Omega() on the one-axis unit-tier Gaussian fit (Omega = Lambda Lambda', no link residual). NOT covered: the multi-source (phylo+unit) sum, because Julia extract_Omega is defined only for GllvmFit and the phylo_latent fit type (PrecisionMultivariateFit) has no method; the GllvmFit K_phy route is a different phylogenetic parametrisation from R phylo_latent",
 "ext_profile_cross_rho": "numeric: compares logLik (pll.k), delta_deviance (pdd.k) and best_rho of a 5-point rho sweep refitting a one-axis kernel_latent model on K* (24+16 nodes)",
 "ext_extract_Gamma": "numeric: compares the Gamma block (rows t1,t2; cols t3,t4) of the Lambda Lambda' shared covariance (G.i.j) and logLik of a one-axis kernel_latent fit on K* (rho=0.5; 24+16 nodes)",
 "ext_extract_coevolution_modules": "numeric: compares module_1 singular value, squared share, sign-oriented row/column axis loadings and the standardised cross block R from the same fit as ext_extract_Gamma (rank-1 block, so module_2 is numerically zero and not compared)",
 "ext_predict_missing_imputed": "numeric (imputed() half only): Gaussian one-axis fit with a site-level predictor x missing at 30/150 sites, x ~ N(mu_x, s_x^2); compares logLik, intercepts, slope bx, mux, sdx, sigma_eps and the conditional mode of x at every site (xhat.k) from imputed(rows='all') vs fit_gaussian_mi_fiml + imputed(). predict_missing() is NOT compared here: Julia needs a caller-supplied mask and supports only some routes, R reads the response NAs from the fit",
 "ext_temporal": "numeric: AR1 temporal_indep and temporal_latent(d=1, unique=TRUE) on one 40-series x 12-occasion x 3-trait panel; compares logLik, trait means, AR1 phi, the implied temporal covariance Sigma_T (rotation free) and sigma_eps. forecast/profile/bootstrap/compare_temporal not compared",
 "ext_gllvm_julia_bridge": "numeric: R gllvm_julia_fit(Y, family='poisson', num.lv=1) through JuliaCall (the R-to-Julia bridge) vs native Julia fit_gllvm(Y; family=Poisson(), K=1) on the same 5-trait x 150-unit Poisson data; compares logLik, intercepts and Lambda Lambda' (rotation free). Tests the bridge marshalling, not R gllvmTMB's own engine. Needs JuliaCall in R; run_one.sh sets JULIA_HOME, GLLVMODELS_JL_PATH and LD_PRELOAD (libunwind) for this row only",
 "ext_extract_repeatability": "numeric: compares per-trait extract_repeatability() point estimates (rep.t) and extract_ICC_site() (icc.t) plus logLik on the str_repeatability_twolevel fixture (two-level Gaussian, latent d=1 + unique at both tiers). Julia extract_repeatability/extract_ICC_site on fit_twolevel_gaussian(K_B=1,K_W=1); point estimates only (Julia gives no CI columns). R ICC adds its observation residual sigma_eps^2 to v_W (boundary ~8e-4, see str_twolevel_gaussian), negligible here",
 "ext_isdm": "numeric: 3-source iSDM (gbif, lit Poisson-log; survey Bernoulli-cloglog), 4 traits x 80 cells, latent(d=1, unique=FALSE) with trait:env and trait:source reporting terms; compares logLik, the 16 fixed coefficients and Lambda Lambda' (rotation free). Both sides Laplace",
})
for rid, ft, rc, jc in feat:
    if rid == "ext_extract_Sigma": add(rid, "-", ft, "fit", rc, jc, "Julia uses sigma_y_site as the substitute for extract_Sigma (the Julia fit has no extract_Sigma method)")
    elif rid in RUN: add(rid, "-", ft, "fit", rc, jc, "")
    elif rid == "ext_update": add(rid, "-", ft, "fit", rc, jc, "no Julia update() for GllvmFit: GLLVModels.jl defines update only for TemporalGaussianFit (no Julia row defined, same precedent as str_phylo_latent_poisson)")
    elif rid in NUM_NOTES: add(rid, "-", ft, "fit", rc, jc, NUM_NOTES[rid])
    elif rid in BEH: add(rid, "-", ft, "fit", rc, jc, "behaviour-only: both sides run without error; numeric output not compared")
    else: add(rid, "-", ft, "not_run", rc, jc, WHY.get(rid, NR))
# ---- R features with no Julia equivalent ----
mj = [
 ("miss_plot_Sigma","plot_Sigma_table/plot_Sigma_heatmap/plot_Sigma_comparison/plot_correlations/plot_anisotropy/plot_anisotropy2/plot_loadings_confidence_eye/plot_rotated_loadings/plot() methods","plotting"),
 ("miss_screen","screen_gllvmTMB / screen_control / screen_table (pre-fit screening)","no Julia export"),
 ("miss_ridge_path","ridge_path","no Julia export"),
 ("miss_fixed_effect_priors","fixed_effect_priors / gllvmTMBcontrol priors","Julia has fit_gllvm(priors=) prior tables for limited routes"),
 ("miss_miss_control","miss_control / impute_model / phylo_signal_mi (modelled missing predictors)","Julia has fit_gllvm_mi* (different API)"),
 ("miss_make_mesh","make_mesh / get_crs / add_utm_columns (SPDE mesh helpers)","Julia has spde_mesh_grid/delaunay; no add_utm/get_crs"),
 ("miss_pedigree","pedigree_to_A / pedigree_to_Ainv_sparse","no Julia export"),
 ("miss_meta_V","meta_V / block_V / meta_known_V / meta (known sampling covariance)","no Julia export found"),
 ("miss_confirmatory_lambda","confirmatory_lambda / suggest_lambda_constraint(s) / lambda_constraint","Julia has loading_profile confirmatory internals only"),
 ("miss_gllvmTMB_wide","gllvmTMB_wide / traits() wide-format interface","Julia gllvm(@formula,Y,data) is a different front end"),
 ("miss_column_coef","column_coef / phylo_coef / animal_coef / kernel_coef / spatial_coef; slope/phylo_slope/...","no Julia export found"),
 ("miss_spatial","spatial_latent/indep/dep/scalar (SPDE spatial terms through formula)","Julia has fit_spde_latent_gllvm(mesh) - different interface; fit_spatial_dep_gllvm not implemented"),
 ("miss_family_gengamma","gengamma / delta_gengamma / gamma_mix / lognormal_mix / nbinom2_mix / delta_*_mix / delta_poisson_link_* / delta_truncated_nbinom1/2","no latent-variable gengamma: fit_gengamma_independent fits generalised gamma without latent variables; the delta and mixture families are absent"),
 ("miss_categorical","categorical / cumulative_logit / multinomial predictor-model families","Julia Multinomial has no latent variables"),
 ("miss_VP_gr","VP / gr / phylo_rr / spde deprecated aliases","aliases"),
]
add("fam_truncated_nbinom1","truncated_nbinom1","zero-truncated NB1","fit","truncated_nbinom1()","(none)","no Julia family; R call refused/unsupported in this version")
# miss rows with a Julia twin on a GLLVModels.jl PR (6 Dec, gllvm-build-1206; 1680 and 1681 are merged; 1677 and 1678 were closed, 1679 and the screen functions on main replace them). The JROW is defined only when the
# Julia function exists, so on main the row stays MISSING_IN_JULIA (NO_JULIA_ROW_DEFINED); with the draft PR it is scored.
MJ_NUM = {
 "miss_fixed_effect_priors": ("fixed_effect_priors('logit',...); gllvmTMBcontrol(fixed_effect_priors=pri), binomial()",
   "fixed_effect_priors(\"logit\";...); fit_gllvm_cov(Y;family=Binomial(),X,K=1,priors=table from pri) (GLLVModels.jl#1679)",
   "numeric (Binomial logit only; Julia priors= route is fit_gllvm_cov): MAP fit of 0+trait+x1+latent(d=1) on bin_x with intercept_scale=2, slope_scale=0.5, additional_variance=0.7; compares penalised logLik, intercepts, x1 slope, prior nll and the two prior SDs. No probit/Gaussian fit, no loading-ridge or interval parity"),
 "miss_plot_Sigma": ("attr(plot_Sigma_table/plot_Sigma_heatmap/plot_correlations(fit), 'gllvmTMB_data')",
   "plot_Sigma_table/plot_Sigma_heatmap/plot_correlations(fit).data (#1680)",
   "numeric (plot data only, Gaussian latent d=2 on gauss_k2): the rows R stores in attr(p,'gllvmTMB_data') for the three covariance-table plots; compares table estimates and pair labels in plotted order, heatmap cells and unit-tier correlations. plot_Sigma_comparison, plot_anisotropy(2), loadings plots, plot() methods, drawing/eye arguments and non-Gaussian fits are not covered"),
 "miss_categorical": ("gllvmTMB(value~0+trait+(0+trait):x2+mi(hab),impute=list(hab=impute_model(hab~x2,family=categorical()/cumulative_logit())))",
   "fit_mi_discrete_gllvm(Y,x,Z,Xx;predictor=:categorical/:cumulative_logit) (#1681)",
   "numeric (one missing 3-level predictor, Gaussian response, no latent): hab = cut(x1) on gauss_x, missing at 15 sites; categorical() and cumulative_logit() fits (ordered keys *.ord_*); compares logLik, intercepts, x2 slopes, level effects (treatment form), sigma_eps, predictor-model coefficients and cutpoints. Latent axes, non-Gaussian responses, grouped/phylo predictor models, several mi() and SEs not covered"),
 "miss_screen": ("screen_gllvmTMB(traits(...)~1+latent(1|unit,d=1),family=binomial()); screen_table(traits/pairs)",
   "screen_gllvmtmb(Y;family=Binomial(),unit=1:n,latent_rank=1); screen_table(s,:traits/:pairs)",
   "numeric (binomial trait/pair core only): bin_logit plus a duplicate, a complement and a rare trait with scattered NAs; compares per-trait prevalence, counts and severity, and per-pair phi, discordant count, Hamming rate, n and severity. separation, known_groups/affine certificates, weights, missing, design/units tables are not covered"),
}
# Antigravity 16 Dec (refs #1649): seven rows whose Julia side landed on main after the catalogue was written.
# They are no longer static: run_scorecard.sh runs export_check.jl, which looks each listed Julia name up in
# GLLVModels (exported / defined but not exported / absent), and compare.py scores the row from that check.
EXPORT_CHECK = {
 "miss_ridge_path": ("ridge_path", "export check: ridge_path (GLLVModels.jl#1668)"),
 "miss_miss_control": ("miss_control / impute_model / phylo_signal_mi", "export check: miss_control / impute_model / phylo_signal_mi (GLLVModels.jl#1671). PARTIAL (Shinichi, 7 Dec): disp_group deferred"),
 "miss_make_mesh": ("make_mesh / get_crs / add_utm_columns", "export check: make_mesh / get_crs / add_utm_columns (GLLVModels.jl#1672)"),
 "miss_pedigree": ("pedigree_to_A / pedigree_to_Ainv_sparse", "export check: pedigree_to_A / pedigree_to_Ainv_sparse (GLLVModels.jl#1663)"),
 "miss_meta_V": ("meta_V / block_V / meta_known_V", "export check: meta_V / block_V / meta_known_V (GLLVModels.jl#1665; #1665 notes the known-V fit itself is still absent)"),
 "miss_spatial": ("spatial_latent / spatial_indep / spatial_dep / spatial_scalar", "export check: spatial_latent / spatial_indep / spatial_dep / spatial_scalar (GLLVModels.jl#1674 added spatial_latent). MATCH for spatial_latent only (Shinichi, 7 Dec): Gaussian, d=1, unique=false, pinned against R by the Julia tests of #1674"),
 "miss_confirmatory_lambda": ("confirmatory_lambda / suggest_lambda_constraint / suggest_lambda_constraints", "export check: confirmatory_lambda / suggest_lambda_constraint / suggest_lambda_constraints"),
 "miss_column_coef": ("column_coef / phylo_coef / animal_coef / kernel_coef / spatial_coef", "export check: column_coef / phylo_coef / animal_coef / kernel_coef / spatial_coef. Only column_coef has a fitter (fit_gaussian_column_coef, Gaussian, IID); the other four are formula markers without one"),
 "miss_VP_gr": ("VP / gr / phylo_rr / spde", "export check: VP / gr / phylo_rr / spde (GLLVModels.jl#1673; gr/spde/VP deliberately unexported bare names). MATCH (Shinichi, 7 Dec): pinned against an R fixture by the Julia tests of #1673"),
}
for rid, ft, n in mj:
    if rid in MJ_NUM: rc_, jc_, nt = MJ_NUM[rid]; add(rid, "-", ft, "fit", rc_, jc_, nt)
    elif rid in EXPORT_CHECK: jc_, nt = EXPORT_CHECK[rid]; add(rid, "-", ft, "export_check_jl", ft.split(" ")[0], jc_, nt)
    else: add(rid, "-", ft, "static_missing_jl", ft.split(" ")[0], "(none)", n)
# ---- Julia-only exported features ----
jo = [
 ("jonly_compoisson","Conway-Maxwell-Poisson","fit_gllvm(Y;family=COMPoisson())"),
 ("jonly_hurdle","Hurdle Poisson/NB, Beta-hurdle","fit_hurdle_poisson_gllvm/fit_hurdle_nb_gllvm"),
 ("jonly_ordered_beta","OrderedBeta","fit_ordered_beta_gllvm"),
 ("jonly_exponential","Exponential family","fit_exponential_gllvm"),
 ("jonly_va","variational fits (VA) Poisson/Binomial/NB/Gamma/Beta/Exponential","fit_poisson_gllvm_va, ..."),
 ("jonly_quadratic","quadratic (unimodal) GLLVM","fit_quadratic_gllvm"),
 ("jonly_rrr_constrained","reduced-rank regression / concurrent (constrained) ordination","fit_rrr_gllvm, fit_constrained_gllvm"),
 ("jonly_fourthcorner","fourth-corner model","fit_fourthcorner_gllvm"),
 ("jonly_row_effects","row effects fixed/random","fit_roweffect_gllvm, fit_row_random_gllvm"),
 ("jonly_cv","cross-validation","cv_gllvm"),
 ("jonly_relaxed_clock","relaxed clock / branch RE / EM phylogeny","fit_relaxed_clock, fit_branch_re, fit_em_phylo"),
 ("jonly_felsenstein","Felsenstein contrasts","felsenstein_contrasts"),
 ("jonly_gp1","generalized Poisson","fit_gp1_gllvm"),
 ("jonly_pervar_gaussian","Gaussian per-variable residual variance (pervar)","fit_gaussian_pervar_gllvm"),
 ("jonly_em_fa_ppca","EM factor analysis / PPCA init","em_fa, ppca_init"),
 ("jonly_aghq","adaptive Gauss-Hermite integration (aghq=)","fit_gllvm(...;aghq=)"),
]
# jonly rows whose R twin already exists in gllvmTMB c6a2bce (6 Dec, gllvm-day-1206; mappings per gllvmTMB draft PRs #2069-#2072)
JO_NUM = {
 "jonly_va": ("gllvmTMB(...,family=poisson(),control=gllvmTMBcontrol(integration='va'))", "fit_poisson_gllvm_va(Y;K=1)",
   "numeric (Poisson VA only): R integration='va' vs Julia fit_poisson_gllvm_va(K=1) on pois; compares the ELBO (R -score$negative_elbo_gh; rule VA-ELBO on both sides) and Lambda Lambda' (rotation free). The Binomial/NB/Gamma/Beta/Exponential VA fitters are not compared"),
 "jonly_fourthcorner": ("~0+trait+x1:tr1+x2:tr1+latent(d=1)", "fit_fourthcorner_gllvm(Y;family=Poisson(),Xenv=[x1 x2],TR,K=1)",
   "numeric: fourth corner as per-trait intercepts + x1:tr1 + x2:tr1 (fixed species trait tr1 = -1,-0.5,0,0.5,1) + latent(d=1) on pois_x; compares logLik, intercepts, the two C coefficients and Lambda Lambda'"),
 "jonly_rrr_constrained": ("latent(0+trait|site,d=1,unique=FALSE,lv=~x1); ~0+trait+trait:x1", "fit_constrained_gllvm(Y;X=x1,K=1); fit_rrr_gllvm(Y;X=x1,K=1)",
   "numeric: constrained ordination latent(d=1, lv=~x1) vs fit_constrained_gllvm (logLik, per-trait x1 effects Lambda B', Lambda Lambda') and full-rank RRR (K=q=1) vs the per-trait Poisson GLM 0+trait+trait:x1 (m.rrr_ll, intercepts, slopes) on pois_x. Rank-deficient RRR (K<q) has no R twin and is not compared"),
 "jonly_pervar_gaussian": ("latent(0+trait|site,d=1,unique=TRUE), gaussian()", "fit_gaussian_pervar_gllvm(Y;K=1)",
   "numeric: Gaussian latent(d=1, unique=TRUE) vs fit_gaussian_pervar_gllvm(K=1) on gauss; compares logLik (exact), intercepts, Lambda Lambda' and per-trait residual variance d.phi2 (R unique variance sd_B^2 plus its fixed sigma_eps^2 floor, about 8e-7; only the sum is identified). SEs not compared"),
 "jonly_aghq": ("gllvmTMBcontrol(aghq=9L, aghq_ridge=Inf)", "fit_gllvm(Y;family=Poisson(),K=1,aghq=9)",
   "numeric: unpenalised 9-node adaptive Gauss-Hermite on both sides (rule AGHQ9; R aghq_ridge=Inf because the R default ridge 2 penalises the loadings and Julia's AGHQ is unpenalised) on pois; compares logLik, intercepts, SEs and Lambda Lambda'"),
 "jonly_em_fa_ppca": ("latent(0+trait|site,d=1,unique=TRUE/FALSE), gaussian()", "em_fa(Yc,1); ppca_init(Yc,1)",
   "numeric: em_fa(Yc,1) vs Gaussian latent(d=1, unique=TRUE) (logLik, Lambda Lambda', unique variances psi = diag(total)-diag(shared)) and ppca_init(Yc,1) vs latent(d=1, unique=FALSE) (m.ppca_ll, Lambda Lambda', sigma_eps) on gauss. Julia centres the traits; R's ML intercepts are the trait means, so log-likelihoods are comparable. R keeps a small fixed residual floor that the centred FA model lacks (see gllvmTMB #2072)"),
}
for rid, ft, jc in jo:
    if rid in JO_NUM: rc_, jc_, nt = JO_NUM[rid]; add(rid, "-", ft, "fit", rc_, jc_, nt)
    else: add(rid, "-", ft, "static_missing_r", "(none)", jc, "Julia-only exported feature")
# ---- second fixtures (night-gllvm-1206n, 6 Dec): same calls as the base row on a second dataset (sim_data.R SPEC2)
S2 = [
 ("fam_poisson_log_s2","poisson","log link d=1, second dataset (seed 211, p=6, n=120)","family=poisson() on pois_s2","fit_gllvm(Y;family=Poisson(),K=1)","second fixture of fam_poisson_log"),
 ("fam_binomial_logit_s2","binomial","logit Bernoulli, second dataset (seed 212, p=5, n=250)","binomial(link='logit') on bin_logit_s2","fit_gllvm(Y;family=Binomial(),K=1,link=LogitLink())","second fixture of fam_binomial_logit"),
 ("fam_nbinom2_s2","nbinom2","per-trait phi, second dataset (seed 213, p=6, n=180)","nbinom2() on nb2_s2","fit_gllvm(Y;family=NegativeBinomial(),disp_group=:species)","second fixture of fam_nbinom2"),
 ("fam_gamma_log_s2","Gamma","log, per-trait shape, second dataset (seed 214, p=6)","Gamma(link='log') on gamma_s2","fit_gllvm(Y;family=Gamma(),disp_group=:species)","second fixture of fam_gamma_log"),
 ("fam_beta_logit_s2","beta","logit, per-trait phi, second dataset (seed 215, p=6, n=180)","Beta() on beta_s2","fit_gllvm(Y;family=Beta(),K=1)","second fixture of fam_beta_logit"),
 ("fam_gaussian_k2_s2","gaussian","latent d=2, second dataset (seed 216, p=5, n=150)","latent(...,d=2,unique=FALSE) on gauss_k2_s2","fit_gllvm(Y;family=Normal(),K=2)","second fixture of fam_gaussian_k2"),
 ("fam_ordinal_probit_s2","ordinal_probit","per-trait cutpoints, second dataset (seed 217, p=6, n=180)","ordinal_probit() on ord_probit_s2","fit_ordinal_gllvm_pertrait(Y;K=1,link=ProbitLink())","second fixture of fam_ordinal_probit"),
 ("fam_poisson_missing_cells","poisson","missing response cells (10% NA)","family=poisson(), NA rows dropped (pois_na)","fit_gllvm(Y0;family=Poisson(),K=1,mask=mask)","second fixture: unbalanced cells; Julia SEs from confint(...;mask)"),
 ("fam_binomial_missing_cells","binomial","logit Bernoulli, missing response cells (10% NA)","binomial(), NA rows dropped (bin_na)","fit_gllvm(Y0;family=Binomial(),K=1,mask=mask)","second fixture: unbalanced cells; Julia SEs from confint(...;mask)"),
 ("fam_nbinom2_missing_cells","nbinom2","per-trait phi, missing response cells (10% NA)","nbinom2(), NA rows dropped (nb2_na)","fit_gllvm(Y0;family=NegativeBinomial(),disp_group=:species,mask=mask)","second fixture: unbalanced cells; Julia SEs from confint(...;mask)"),
 ("fam_gamma_missing_cells","Gamma","log, per-trait shape, missing response cells (10% NA)","Gamma(link='log'), NA rows dropped (gamma_na)","fit_gllvm(Y0;family=Gamma(),disp_group=:species,mask=mask)","second fixture: unbalanced cells; Julia SEs from confint(...;mask)"),
]
for r in S2: add(r[0], r[1], r[2], F, r[3], r[4], r[5])
# ---- second fixtures, batch B (night-gllvm-1206n, 6 Dec): sim_data.R SPEC3 + bin_ntv; offsets on NB2 and cloglog Binomial
S3 = [
 ("fam_nbinom1_s2","nbinom1","per-trait phi, second dataset (seed 232, p=6, n=200)","nbinom1() on nb1_s2","fit_gllvm(Y;family=NB1(),K=1)","second fixture of fam_nbinom1"),
 ("fam_tweedie_s2","tweedie","per-trait phi, power pinned 1.5, second dataset (seed 233, p=6)","tweedie(p=1.5) on tweedie_s2","fit_tweedie_gllvm_grouped(Y;K=1,power=1.5)","second fixture of fam_tweedie"),
 ("fam_lognormal_s2","lognormal","closed form, second dataset (seed 234, p=6)","lognormal() on lognormal_s2","fit_gllvm(Y;family=Lognormal(),K=1)","second fixture of fam_lognormal"),
 ("fam_truncated_poisson_s2","truncated_poisson","zero-truncated, second dataset (seed 235, p=6, n=180)","truncated_poisson() on trpois_s2","fit_gllvm(Y;family=TruncatedPoisson(),K=1)","second fixture of fam_truncated_poisson"),
 ("fam_betabinomial_s2","betabinomial","per-trait phi, N=10, second dataset (seed 236, p=6)","betabinomial(), weights=N on betabin_s2","fit_gllvm(Y;family=BetaBinom(),K=1,N=10)","second fixture of fam_betabinomial"),
 ("fam_zi_poisson_s2","zi_poisson","zero-inflated Poisson, second dataset (seed 237, p=6)","zi_poisson() on zip_s2","fit_zip_gllvm(Y;K=1)","second fixture of fam_zi_poisson"),
 ("fam_student_fixed_df_s2","student","fixed df=4, per-trait scale, second dataset (seed 238, p=6)","student(df=4) on student_s2","fit_gllvm(Y;family=StudentTFamily(4.0),disp_group=:species)","second fixture of fam_student_fixed_df"),
 ("fam_binomial_probit_s2","binomial","probit Bernoulli, second dataset (seed 239, p=5, n=250)","binomial(link='probit') on bin_probit_s2","fit_gllvm(Y;family=Binomial(),link=ProbitLink())","second fixture of fam_binomial_probit"),
 ("fam_binomial_cloglog_s2","binomial","cloglog Bernoulli, second dataset (seed 240, p=5, n=250)","binomial(link='cloglog') on bin_cloglog_s2","fit_gllvm(Y;family=Binomial(),link=CLogLogLink())","second fixture of fam_binomial_cloglog"),
 ("fam_ordinal_logit_s2","ordinal_logit","per-trait cutpoints, second dataset (seed 241, p=6)","ordinal_logit() on ord_logit_s2 (tightened nlminb control as fam_ordinal_logit)","fit_ordinal_gllvm_pertrait(Y;K=1,link=LogitLink())","second fixture of fam_ordinal_logit"),
 ("fam_poisson_log_k2_s2","poisson","log link d=2, second dataset (seed 242, p=7, n=180)","latent(...,d=2) poisson() on pois_k2_s2","fit_gllvm(Y;family=Poisson(),K=2)","second fixture of fam_poisson_log_k2"),
 ("fam_binomial_varying_trials","binomial","logit, per-unit trials N in 2..10 (weights)","binomial(), weights=N on bin_ntv","fit_gllvm(Y;family=Binomial(),K=1,N=Nmat)","second fixture of fam_binomial_trials: unequal trials per unit (y thinned hypergeometrically from Bin(10,p), so y ~ Bin(N_i,p))"),
 ("cov_nbinom2_offset","nbinom2","offset(0.3*x1)","nbinom2(), offset(off) on nb2_x","fit_gllvm(Y;family=NegativeBinomial(),disp_group=:species,offset=O)","second fixture of cov_poisson_offset (count family NB2); Julia intercept SEs from confint(fit,Y;offset)"),
 ("cov_binomial_offset","binomial","cloglog, offset(0.3*x1)","binomial(link='cloglog'), offset(off) on bin_cloglog","fit_gllvm(Y;family=Binomial(),link=CLogLogLink(),offset=O)","second fixture of cov_poisson_offset; R allows binomial offsets with cloglog only; Julia intercept SEs from confint(fit,Y;offset)"),
]
for r in S3: add(r[0], r[1], r[2], F, r[3], r[4], r[5])
# ---- second fixtures, batch C (night-gllvm-1206n, 6 Dec): sim_data.R SPEC4
S4 = [
 ("cov_poisson_x_s2","poisson","shared covariate x1, second dataset (seed 251, gamma -0.5)","~0+trait+x1 on pois_x_s2","fit_gllvm_cov(Y;family=Poisson(),X)","second fixture of cov_poisson_x"),
 ("cov_binomial_x_s2","binomial","shared covariate x1, second dataset (seed 252, gamma 0.7)","~0+trait+x1 on bin_x_s2","fit_gllvm_cov(Y;family=Binomial(),X)","second fixture of cov_binomial_x"),
 ("cov_nbinom2_x_s2","nbinom2","shared covariate x1, second dataset (seed 253, gamma -0.3)","~0+trait+x1, nbinom2() on nb2_x_s2","fit_nb_gllvm_grouped_cov(Y;X)","second fixture of cov_nbinom2_x"),
 ("cov_ordinal_x_s2","ordinal_probit","shared covariate x1, second dataset (seed 254, gamma -0.6)","~0+trait+x1, ordinal_probit() on ord_x_s2","fit_ordinal_gllvm_pertrait_cov(Y;X)","second fixture of cov_ordinal_x"),
 ("cov_gaussian_x_s2","gaussian","shared covariate x1, second dataset (seed 255, gamma -0.4)","~0+trait+x1 on gauss_x_s2","fit_gaussian_gllvm(Y;K=1,X)","second fixture of cov_gaussian_x"),
 ("fam_binomial_logit_k2","binomial","logit Bernoulli, latent d=2 (seed 256, p=7, n=250)","latent(...,d=2), binomial() on bin_k2","fit_gllvm(Y;family=Binomial(),K=2)","second fixture of fam_binomial_logit with two latent axes"),
 ("fam_nbinom2_k2","nbinom2","per-trait phi, latent d=2 (seed 257, p=6, n=250)","latent(...,d=2), nbinom2() on nb2_k2","fit_gllvm(Y;family=NegativeBinomial(),K=2,disp_group=:species)","second fixture of fam_nbinom2 with two latent axes"),
 ("fam_gamma_log_k2","Gamma","log, per-trait shape, latent d=2 (seed 258, p=6, n=200)","latent(...,d=2), Gamma(link='log') on gamma_k2","fit_gllvm(Y;family=Gamma(),K=2,disp_group=:species)","second fixture of fam_gamma_log with two latent axes"),
]
for r in S4: add(r[0], r[1], r[2], F, r[3], r[4], r[5])
# ---- second fixtures, batch D (night-gllvm-1206n, 6 Dec): structured rows (sim_data.R batch D: phylo2, gauss_rep_unbal, kern2)
S5 = [
 ("str_phylo_latent_d1_s2","gaussian","phylo_latent d=1, second tree (50 species, 5 traits)","phylo_latent(species,d=1,tree) on phylo2","fit_phylo_latent_gllvm(Y,species;d=1,tree=newick)","second fixture of str_phylo_latent_d1"),
 ("str_phylo_latent_unique_s2","gaussian","phylo_latent d=1 unique=TRUE, second tree","phylo_latent(...,unique=TRUE) on phylo2","fit_phylo_latent_gllvm(...;unique=true)","second fixture of str_phylo_latent_unique"),
 ("str_phylo_indep_s2","gaussian","phylo_indep, second tree","phylo_indep(0+trait|species,tree) on phylo2","fit_kernel_indep_gllvm(Y,vcv,groups)","second fixture of str_phylo_indep"),
 ("str_phylo_dep_s2","gaussian","phylo_dep, second tree","phylo_dep(0+trait|species,tree) on phylo2","fit_kernel_dep_gllvm(Y,vcv,groups)","second fixture of str_phylo_dep"),
 ("str_dep_unit_gaussian_unbal","gaussian","dep unit tier, unbalanced replicates (1-6 per unit)","dep(0+trait|unit) on gauss_rep_unbal","fit_gllvm(Y;family=Normal(),grouping=[GroupingTerm(:unit;mode=:dep)],unit=ind)","second fixture of str_dep_unit_gaussian: unbalanced groups"),
 ("str_indep_unit_gaussian_unbal","gaussian","indep unit tier, unbalanced replicates","indep(0+trait|unit) on gauss_rep_unbal","fit_gllvm(Y;family=Normal(),grouping=[GroupingTerm(:unit;mode=:indep)],unit=ind)","second fixture of str_indep_unit_gaussian: unbalanced groups"),
 ("str_latent_unique_unit_gaussian_unbal","gaussian","latent + unique (Psi), unbalanced replicates","latent(...,unique=TRUE) on gauss_rep_unbal","fit_gllvm(Y;family=Normal(),grouping=[GroupingTerm(:unit;mode=:latent,rank=1,unique=true)],unit=ind)","second fixture of str_latent_unique_unit_gaussian: unbalanced groups"),
 ("str_kernel_latent_s2","gaussian","kernel_latent, spatial exponential kernel (60 points)","kernel_latent(individual,K,d=1) on kern2","fit_kernel_latent_gllvm(Y,K,groups,1)","second fixture of str_kernel_latent (a spatial kernel instead of a pedigree A)"),
]
for r in S5: add(r[0], r[1], r[2], F, r[3], r[4], r[5])
# ---- second fixtures, batch E (night-gllvm-1206n, 6 Dec): method / extractor rows rerun on the seed-2 copies of their base datasets
# (rows_r.R E2_MAP / E2_ROWS). Rows that were added to rows.tsv by hand have no tuple here; rows.tsv holds the full list.
E2 = "ext_logLik_AIC_BIC ext_coef_tidy ext_vcov ext_standard_errors ext_fitted ext_predict ext_confint_wald ext_confint_profile ext_extract_Sigma ext_extract_Sigma_table ext_extract_communality ext_extract_correlations ext_extract_residual_cov_cor ext_extract_proportions ext_extract_ordination_getLV ext_extract_latent_scores ext_extract_loadings ext_extract_Omega ext_extract_cutpoints ext_extract_rotated_loadings_table ext_select_lv ext_anova_lrt ext_profile_targets_tmbprofile ext_diagnostics ext_confint_inspect ext_compare_Sigma_table ext_prior_table_probit ext_prior_table_gaussian jonly_va jonly_rrr_constrained jonly_fourthcorner jonly_pervar_gaussian jonly_em_fa_ppca jonly_aghq ext_boundary_lrt ext_tmbprofile_wrapper".split()
for rid in E2:
    b = next((r for r in R if r[0] == rid), None)
    if b: add(rid + "_e2", b[1], b[2], F, b[4], b[5], "second fixture of %s: same code on the seed-2 copies of its base datasets (E2_MAP)" % rid)
# ---- second fixtures, batch F (night-gllvm-1206n, 6 Dec): <row>_seed2 reruns the base row code on DATADIR/seed2 (sim_data.R rerun with
# every seed + 1000; rows_r.R seed2_dir / SEED2_ROWS). Rows added to rows.tsv by hand have no tuple here; rows.tsv holds the full list.
SEED2 = "ext_extract_repeatability ext_extract_phylo_signal ext_extract_lv_effects ext_extract_Gamma ext_extract_coevolution_modules ext_loading_ci ext_loading_profile ext_flag_unreliable_loadings ext_profile_cross_rho ext_make_cross_kernel ext_predict_missing_imputed ext_temporal ext_temporal_methods str_animal_latent str_repeatability_twolevel".split()
for rid in SEED2:
    b = next((r for r in R if r[0] == rid), None)
    if b: add(rid + "_seed2", b[1], b[2], F, b[4], b[5], "second fixture of %s: same code on the seed+1000 copy of every dataset (DATADIR/seed2)" % rid)
# ---- second fixtures, batch G (night-gllvm-1206n, 6 Dec): <row>_seed2 for the last single-dataset PASS family rows (rows_r.R batch G)
for rid in "fam_gaussian_identity fam_binomial_trials fam_truncated_nbinom2 fam_delta_gamma fam_delta_lognormal fam_zi_binomial cov_gaussian_pertrait_slope".split():
    b = next((r for r in R if r[0] == rid), None)
    if b: add(rid + "_seed2", b[1], b[2], F, b[4], b[5], "second fixture of %s: same code on the seed+1000 copy of every dataset (DATADIR/seed2)" % rid)
# ---- rows of rows5.tsv (22 Dec): each one replaces the tuple of the same name above, or is added at the end
for l in list(open("rows5.tsv"))[1:]:
    t = tuple(l.rstrip("\n").split("\t")); i = next((i for i, r in enumerate(R) if r[0] == t[0]), None)
    if i is None: R.append(t)
    else: R[i] = t
with open("rows.tsv", "w") as f:
    f.write("row_id\tfamily\tfeature\tkind\tr_call\tjulia_call\tnotes\n")
    for r in R: f.write("\t".join(x.replace("\t", " ") for x in r) + "\n")
print(len(R), "rows")
