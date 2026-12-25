# Parity scorecard (gllvmTMB vs GLLVModels.jl): decisions

Decisions about row statuses, drivers and tolerances, with evidence. No package code, tolerance, default or golden is changed by anything below. Dates are 2026. Row notes in `rows.tsv` carry the one-line version.

## 4 Dec: tolerance rules approved for the #1649 scorecard ONLY (Shinichi, 3 Dec 2026, via Brian)

- Approved: an absolute floor of 1e-4 when |value| < 0.05, and skipping `d.df.*` quantities above about 1e3 on either side (flat likelihood at the Gaussian limit; df is not identified). The skip is written in the row notes; it is a scorecard skip, not a package skip.
- Where: `compare.py` (`ABS_FLOOR`, `ABS_FLOOR_BELOW`, `DF_SKIP`), added in commit b0145dc9a.
- Scope: this scorecard (GLLVModels.jl #1649) only. It does NOT apply to DRModels.jl #1689, which is pending Shinichi's 3 PM card.
- No new skip and no other tolerance edit was made on 4 Dec.

## 4 Dec: ext_extract_Sigma note
The row note now says Julia uses `sigma_y_site` as the substitute for `extract_Sigma` (the Julia fit has no `extract_Sigma` method; the driver computes Lambda Lambda' + diag link residual). Label only; the comparison and the PASS are unchanged.

## 4 Dec: Item 3 (Shinichi, relayed by Brian)

### ext_update -> MISSING_IN_JULIA (decided)
GLLVModels.jl defines `update` only for `TemporalGaussianFit`; there is no `update(::GllvmFit)` and none for the non-Gaussian fits, so no Julia call matches R's generic `update(fit)`. The Julia row definition (`JROW["ext_update"]`) is removed, so `jl_driver.jl` raises `NO_JULIA_ROW_DEFINED` and `compare.py` classes the row `MISSING_IN_JULIA` (same precedent as `str_phylo_latent_poisson`). Previously `HARNESS_ERROR` (MethodError on a call that has no valid shape). Forcing a temporal-fit call would compare a different model class. Optional follow-up: a feature issue for a generic `update`.

### fam_delta_beta stays ERROR_R (decided: no change)
R's delta families in the pinned gllvmTMB build (c6a2bce) are binomial/Gamma and binomial/lognormal only. `delta_gamma()` / `delta_lognormal()` model a positive continuous part, not a Beta-distributed positive part, so neither is a valid comparator for Julia's `fit_beta_hurdle_gllvm`. No R call with the same model exists, so the R error ("Unsupported delta family: binomial/Beta") is the honest result. Moving it to `MISSING_IN_R` was offered and not chosen.

### str_twolevel_gaussian stays FAIL (decided: documented model difference)
R estimates an observation-level `sigma_eps` (`d.sigma_eps`) on top of `unique=TRUE` at the within tier. It lands on the boundary (8.4e-4) because it is not identified apart from the within-tier unique variance. Julia `fit_twolevel_gaussian` has no such parameter (fixed at 0). Everything else agrees (logLik about 1.9e-7 relative, SB/SW entries, trait means `b.t`). The FAIL is therefore the key-set difference (`d.sigma_eps` R-only). Emitting `d.sigma_eps = 0` from Julia would fail honestly (|0 - 8.4e-4| exceeds the 1e-4 absolute floor); dropping R's `d.sigma_eps` would change what is compared and was not approved. The row is not in `known_gaps.tsv`: it stays red.

## HOLD items (not changed; pending Shinichi)

### fam_ordinal_logit: R-driver `rel.tol 1e-14` (pending Shinichi's 3 PM call, 4 Dec)
The overnight lane (3-4 Dec) pushed an R-driver convergence setting on this one row (`ctl = gllvmTMBcontrol(... optArgs = list(control = list(rel.tol = 1e-14, ...)))` in `rows_r.R`). Left in place. Evidence: R's default `nlminb` stops about 1.5e-8 in logLik short of the optimum on this flat ordinal-logit likelihood, so S.1.2 is 1.5e-4 relative off Julia; with `rel.tol 1e-14` R gives S.1.2 = 0.1270837 against Julia 0.1270836 (Julia is stable from g_tol 1e-7 to 1e-9). The comparison tolerance is untouched. To revert: remove the `ctl =` argument on that one row in `rows_r.R`; the row returns to FAIL on S.1.2 / S.1.5 at 1.5e-4. Open question for Shinichi: is a driver optimiser setting acceptable, or a rule change?

### ft_icc / ft_repeatability
DRModels.jl scorecard rows (FAIL, Shinichi decides the CI centre). HOLD; not touched here.

### ext_ordination_uncertainty: EXISTS_ONLY asymmetry (recorded)
Row is `EXISTS_ONLY` on a Poisson base fit. Real asymmetry: R `ordination_uncertainty` works on the Gaussian base fit; Julia has methods only for single-Y Poisson/NB/Beta/Gamma/Exponential/Binomial fits and `TemporalGaussianFit`, not `GllvmFit`. The row note says so. Optional: a feature issue for a Gaussian `GllvmFit` method.

## 4 Dec (evening, claude-lead2-1204): rows left without a comparison, each needs a comparison RULE (no tolerance edits made)

- **ext_slope_sd_ci (NOT_RUN):** R `slope_sd_ci()` summarises per-trait random-slope SDs (`diag_B_slope`, one intercept and one slope SD per trait). Julia `slope_sd_ci()` takes a `GaussianRandomSlopeFit`, whose group effect `b_g ~ N(0, Sigma_b)` is shared by all traits. Different models; no common fit exists. Proposal: a rule that fits R's shared-effect model (if expressible) or a Julia per-trait slope fit first.
- **ext_diagnose_kernel_separability (NOT_RUN):** R takes two or more fixed kernel matrices and returns a Frobenius-style similarity; Julia takes a fit and returns the smallest principal angle between the B- and W-tier loading spaces. Different estimands. A rule would have to define which common quantity (for example kernel similarity computed from the Julia kernels) is compared.
- **ext_extract_cross_correlations (NOT_RUN):** R needs a multinomial trait and returns a multiple-R of the nominal block against each partner; Julia has no multinomial and returns a positional submatrix of the correlation matrix. Different estimands.
- **ext_profile_phylo_signal (NOT_RUN, claim released):** R `profile_ci_phylo_signal` gives profile bounds only for a `phylo_indep`-type two-component fit and otherwise falls back to Wald; Julia `profile_phylo_signal` is defined on `GllvmFit` with a kernel. No matched fit pair was established in this window.
- **Other NOT_RUN rows** (extract_Omega, extract_Gamma, coevolution_modules, predict_cross_covariance, predict_missing_imputed, temporal, isdm, bridge, str_*_unit_gaussian, extract_repeatability): untouched, reasons unchanged.
- **ext_getREsd (EXISTS_ONLY), ext_simulate_unit_trait / ext_bootstrap_Sigma / ext_confint_bootstrap / ext_predictive_check / ext_ordiplot (EXISTS_ONLY, RNG or plot rows):** left EXISTS_ONLY. getREsd: R and Julia compute different estimands (Antigravity, #1656 comment). RNG rows need a distributional rule (same seed does not give the same stream across R and Julia); plot rows need a data-extraction rule. No tolerance edits.
- **ext_compare_Sigma_table** is numeric only for the two-fit Sigma comparison (Frobenius, max abs). The R side adds sigma_eps^2 to the diagonal of both Sigma tables because R's `unique = FALSE` Sigma excludes the observation residual that Julia's `sigma_y_site` includes (noted in the row). `compare_loadings` returns different summaries in R (Procrustes Frobenius, per-factor correlation) and Julia (L L' Frobenius, principal angles); `compare_dep_vs_two_psi` / `compare_indep_vs_two_psi` are not run.
- **Fixture notes:** `lvx` and `conf` data are centred because Julia's `X_lv` and confirmatory (`lambda_constraint`) Gaussian fits are zero-mean while R estimates intercepts; with centred data the intercept MLE is exactly 0 and the Lambda information is block diagonal, so loglik and SEs match.

## Earlier decisions already in the repo (for reference)
- `fam_zi_nbinom2` is `KNOWN_GAP` (3 Dec 4:58 PM): see `known_gaps.tsv`.
- Absolute floor 1e-4 below 0.05, and a documented skip of `d.df` above 1e3 (3 Dec PM decisions): see `compare.py`.

## 4 Dec (gllvm-mij-1204, batch 2): numeric drivers added for 7 ext_* rows

Converted to numeric comparison (all PASS on Totoro, 72 -> 78 PASS): ext_flag_unreliable_loadings, ext_extract_Omega (unit tier only; Julia has no extract_Omega method for the phylo_latent fit type), ext_extract_Gamma, ext_extract_coevolution_modules, ext_predict_missing_imputed, ext_temporal. ext_predict_cross_covariance stays unconverted: Julia takes a GllvmFit, R takes a kernel fit (different estimand).

### Q1. ext_isdm FAIL at the absolute floor: widen the floor for this row, or leave FAIL? (rec: leave FAIL, record as optimiser precision)
logLik agrees to 7e-12 and every Lambda Lambda' entry to <1e-5. Two fixed coefficients differ by 1.8e-4 (b.traitsp1_srcsurvey) and 1.1e-4 (sp4 srcsurvey) against the 1e-4 absolute floor. The likelihood is flat in those directions (identical to 7e-12), so this is optimiser stopping precision, not a model difference. No tolerance was changed in code.

### Q2. str_phylo_latent_poisson scope (rec: v1 = Poisson log link only, separate function)
Implemented as `fit_phylo_latent_poisson_gllvm` on branch claude/gllvm-mij-str_phylo_latent_poisson-1204 (separate PR, off main); the Gaussian `fit_phylo_latent_gllvm` is untouched. Matches R |dlogLik| 1.4e-8 on the scorecard data. The row flips from MISSING_IN_JULIA once that PR merges and the driver is added; not counted in the 78 above.

## 5 Dec (gllvm-red2-1205d): numeric drivers for the three str_*_unit_gaussian rows (NOT_RUN -> PASS)

The old NOT_RUN reason ("no model-matched Julia call") is out of date. Julia main exports the explicit-grouping Gaussian route `fit_gllvm(Y; family = Normal(), grouping = [GroupingTerm(:unit; mode = ...)], unit = ind)`, which fits one random covariance on the unit tier plus ONE shared observation-level residual SD. That is the R model `0 + trait + dep|indep|latent(0 + trait | unitf, ...)` with gllvmTMB's scalar `sigma_eps`. With 4 replicates per unit, sigma_eps is identified apart from the unit-tier unique variances, so `d.sigma_eps` is compared too (unlike str_twolevel_gaussian, where it is not identified).

- str_dep_unit_gaussian: `mode = :dep`. PASS, max rel diff 2.0e-5, logLik -980.9434956 both sides.
- str_indep_unit_gaussian: `mode = :indep`. PASS, max rel diff 3.4e-5.
- str_latent_unique_unit_gaussian: `mode = :latent, rank = 1, unique = true`. PASS, max rel diff 9.2e-8.

Each compares 16 quantities (ll, b.t1..4, the 10 unique SB entries, d.sigma_eps). Julia defaults (`g_tol = 1e-5`, `iterations = 100`) were used; no driver optimiser setting, tolerance, skip or package code was changed. Julia SEs are not requested (the grouped fit reports curvature diagnostics, not a coefficient SE table). Full rescore on Totoro at this head: PASS 79 -> 82; no other row changed status.

## 5 Dec night (night-1205n): numeric driver for ext_extract_repeatability (NOT_RUN -> PASS)

The row was NOT_RUN as "covered by str_repeatability_twolevel". It now has its own driver on the same fixture (`gauss_rep`, two-level Gaussian, `latent(d = 1, unique = TRUE)` at both tiers): R `extract_repeatability(fit)` and `extract_ICC_site(fit)`; Julia `extract_repeatability(f)` and `extract_ICC_site(f)` on `fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1)`. Compares logLik, rep.1..4 and icc.1..4 (point estimates only; Julia gives no CI columns).

- PASS, max rel diff 2.7e-6; logLik -971.92982 both sides (2e-10 relative).
- On a two-level fit the unit ICC and the repeatability coincide on both sides (R adds its boundary sigma_eps^2, about 7e-7, to v_W; not visible at this precision).
- Rescore on Totoro (6dc7053 outputs plus this row): PASS 82 -> 83, NOT_RUN 6 -> 5; no other row changed status or value.
- No tolerance, skip, default or package code changed.

## 6 Dec (gllvm-day-1206): numeric drivers for four jonly_* rows (MISSING_IN_R -> PASS)

These rows were static "Julia-only exported feature" entries. The gllvmTMB draft PRs #2069 to #2072 (tests only, no R code) show that gllvmTMB c6a2bce, the pinned build, already fits the same models. The rows now run in both languages on the scorecard fixtures. No gllvmTMB code is involved, and the drivers do not depend on those PRs.

- jonly_va: R `gllvmTMBcontrol(integration = "va")` vs `fit_poisson_gllvm_va(Y; K = 1)` on `pois`. The ELBO is compared under rule `VA-ELBO` on both sides (R `-score$negative_elbo_gh`), together with Lambda Lambda'. PASS, max rel diff 1.5e-6; ELBO -1537.630979 on both sides. Only the Poisson VA fitter is covered; the Binomial, NB, Gamma, Beta and Exponential VA fitters are not.
- jonly_fourthcorner: `0 + trait + x1:tr1 + x2:tr1 + latent(d = 1)` with a fixed species trait tr1 = (-1, -0.5, 0, 0.5, 1) vs `fit_fourthcorner_gllvm(Y; Xenv = [x1 x2], TR, K = 1)` on `pois_x`. Compares logLik, intercepts, both C coefficients and Lambda Lambda'. PASS, max rel diff 4.5e-5; logLik -1540.522634.
- jonly_rrr_constrained: `latent(d = 1, unique = FALSE, lv = ~ x1)` vs `fit_constrained_gllvm(Y; X = x1, K = 1)` (logLik, per-trait x1 effects Lambda B', Lambda Lambda'). Full-rank RRR (K = q = 1) is compared against the per-trait Poisson GLM `0 + trait + trait:x1` (m.rrr_ll, intercepts, slopes). PASS, max rel diff 8.5e-6; logLik -1532.869046. Rank-deficient RRR (K < q) has no R twin and is not compared.
- jonly_em_fa_ppca: `em_fa(Yc, 1)` vs Gaussian `latent(d = 1, unique = TRUE)` (logLik, Lambda Lambda', psi = diag(total) - diag(shared)). `ppca_init(Yc, 1)` vs `latent(d = 1, unique = FALSE)` (m.ppca_ll, Lambda Lambda', sigma_eps). Julia centres the traits; R's ML intercepts are the trait means, so the log-likelihoods are comparable. PASS, max rel diff 7.2e-6; logLik -854.879697.

Second set (same lane, triaged against gllvmTMB c6a2bce; no codex PR):
- jonly_pervar_gaussian: Gaussian `latent(d = 1, unique = TRUE)` vs `fit_gaussian_pervar_gllvm(Y; K = 1)` on `gauss`. The per-trait residual variance d.phi2 is R's unique variance sd_B^2 plus its fixed sigma_eps^2 floor (about 8e-7), because only the sum is identified. PASS, max rel diff 2.7e-5; logLik -854.879697 (1.2e-11 relative). SEs not compared (Julia standard_errors is GllvmFit-only).
- jonly_aghq: unpenalised 9-node adaptive Gauss-Hermite on both sides (rule `AGHQ9`): R `gllvmTMBcontrol(aghq = 9L, aghq_ridge = Inf)` vs `fit_gllvm(Y; family = Poisson(), K = 1, aghq = 9)` on `pois`. `aghq_ridge = Inf` is a driver argument: the R default ridge of 2 penalises the loadings, and Julia's AGHQ has no ridge. No R default was changed. PASS, max rel diff 4.3e-6, SEs included; logLik -1537.021843 (2e-12 relative).
- jonly_exponential: no R twin. gllvmTMB c6a2bce has no exponential family and no way to fix the Gamma shape (no map or fix control; gengamma is rejected). Stays MISSING_IN_R.

Rescore on Totoro (the 36e2f4b outputs plus these six rows, all re-run): PASS 83 -> 89 of 136 (65.4%), MISSING_IN_R 16 -> 10. No other row changed status or value. No tolerance, skip, default or package code changed. Not converted: jonly_hurdle (the two-part mapping in gllvmTMB #2068 awaits its own decision), jonly_quadratic (KNOWN_GAP rec in the codex lane), jonly_row_effects (codex holds it as new R code, #2060), and compoisson, ordered_beta, cv, gp1, felsenstein and relaxed_clock (no R twin; codex triage).

## 6 Dec (gllvm-build-1206): drivers for four MISSING_IN_JULIA rows whose Julia twin is on a draft PR

The Julia code is on four draft GLLVModels.jl PRs that are not merged: #1658 (`fit_phylo_latent_poisson_gllvm`), #1677 (`fixed_effect_priors`), #1678 (`screen_control`, `screen_gllvm`, `screen_table`) and #1680 (`plot_Sigma_table`, `plot_Sigma_heatmap`, `plot_correlations`). Each JROW is defined only when its Julia function exists (`isdefined(GLLVModels, ...)`). On main, jl_driver therefore still raises NO_JULIA_ROW_DEFINED, and the row stays MISSING_IN_JULIA. The official scorecard is unchanged at 89 PASS. With a draft installed, the row is scored.

- str_phylo_latent_poisson (#1658 head 80e7c855): logLik, intercepts and Sigma_phy = Lambda Lambda'. PASS with the draft installed, max rel diff 3.8e-7; logLik -310.140336 on both sides. Two R driver changes, neither a package default:
  - (a) S now uses `extract_Sigma(part = "shared")`. Key convention line 3 defines S as Lambda Lambda', and the family rows already use `shared`. For poisson(), `part = "total"` adds the link residual (about 0.26 to 0.32) to the diagonal. This row had no Julia twin before, so it had never been compared.
  - (b) The R fit uses a tightened nlminb control (`rel.tol = 1e-14`, `optimizer_passes = 3`). With the defaults, R stops at max |grad| 6.6e-4, and S.1.2 sits 1.8e-4 relative from the optimum, which fails rel 1e-4. The tightened run reaches |grad| 1.4e-6. This follows the jonly_aghq `aghq_ridge = Inf` precedent.
  - Question: (rec) keep both. Alternative: keep `total` and add the Poisson link residual on the Julia side. Julia does not report that residual.
- miss_fixed_effect_priors (#1677): MAP fit of `0 + trait + x1 + latent(d = 1)`, binomial logit, on bin_x with intercept_scale = 2, slope_scale = 0.5 and additional_variance = 0.7. Compares penalised logLik, intercepts, the x1 slope, the prior nll and both prior SDs. PASS with the draft installed, max rel diff 2.2e-4, on b.t4 = -0.026, which is under the existing 1e-4 absolute floor. Logit only, because the Julia `priors=` route is `fit_gllvm_cov` (Binomial).
- miss_screen (#1678): the binomial trait and pair core. The data are bin_logit plus a duplicate, a complement and a rare trait, with scattered NAs. 225 quantities: per-trait prevalence, counts and severity; per-pair phi, discordant count, Hamming rate, n and severity. PASS with the draft installed, max rel diff 3.9e-15. Separation, known_groups and the affine certificates, weights, missing, and the design and units tables are not covered.

- miss_plot_Sigma (#1680): plot data only. Julia `plot_Sigma_table`, `plot_Sigma_heatmap` and `plot_correlations` return the rows R stores in `attr(p, "gllvmTMB_data")`, with no plotting dependency (the `ordiplot` precedent). The fit is Gaussian latent(d = 2) on gauss_k2. Compares table estimates and pair labels in plotted order, heatmap cells and unit-tier correlations. PASS with the draft installed: 81 quantities, max rel diff 1.4e-4, on a near-zero correlation under the absolute floor. Not covered: plot_Sigma_comparison, plot_anisotropy(2), the loadings plots, plot() methods, drawing and eye arguments, and non-Gaussian fits.

Rescore on Totoro, using the 6 Dec outputs with these four rows re-run (scorecard-2026-12-06.csv is the main view; scorecard-2026-12-06-with-drafts.csv is the draft view):
- Main Julia project: 89 PASS, unchanged; no row changed.
- Each row's Julia run against its draft: 93 PASS. Only these four rows changed.

No tolerance, skip or package default was changed.

### 6 Dec (gllvm-build-1206), second push: miss_categorical (draft #1681)
- `fit_mi_discrete_gllvm` covers one missing 3-level predictor, a Gaussian response and no latent axes. The data are gauss_x with hab = cut(x1) at -0.5 and 0.5, missing at the 15 sites with unit %% 10 == 5.
- The row reports both predictor models: categorical() softmax, and cumulative_logit() with keys renamed *.ord_*. It compares logLik, intercepts, x2 slopes, the level effects (in treatment form; R's ordered factor uses contr.poly), sigma_eps, the predictor-model coefficients and the cutpoints.
- Same R driver control as str_phylo_latent_poisson: nlminb defaults stop at max |grad| 2.5e-3, and beta_x is then 1.3e-4 off, a FAIL. With the tightened control, |grad| is 1.7e-5.
- PASS with the draft installed: 35 quantities, max rel diff 7.3e-6. Main view: 89 PASS, unchanged. All five drafts installed: 94 PASS.
- Same question as above: (rec) keep the tightened R driver control.

### 6 Dec (night-gllvm-1206n): second fixtures for 11 single-dataset PASS rows
- New rows run the same R and Julia calls as their base row on a second dataset (sim_data.R SPEC2, own seeds 211-224; the existing datasets are byte-identical): fam_{poisson_log, binomial_logit, nbinom2, gamma_log, beta_logit, gaussian_k2, ordinal_probit}_s2 (new seed and shape), and fam_{poisson, binomial, nbinom2, gamma}_missing_cells (about 10% NA cells: R drops the NA rows of the long data, Julia passes mask and takes SEs from confint(...; mask)).
- All 11 PASS (max rel diff 1.6e-6 to 1.0e-4). Parameter counts are compared on all 11; fitted values only where the base row has them, and not on the missing-cell rows (R drops NA cells, so the first six fitted cells are different cells).
- Question: fam_ordinal_probit_s2 uses the same tightened R driver control as fam_ordinal_logit. With nlminb defaults R stops short (Julia logLik higher by 4e-8) and S.1.1 is 1.2e-4 off, a FAIL; with the control it is a PASS at 1.6e-6. (rec) keep the tightened R driver control (a convergence setting; the comparison tolerance is untouched). Alt: use nlminb defaults and accept a FAIL.
- rows.tsv: the 11 rows are appended by hand (the S2 block is also in make_rows.py). Regenerating rows.tsv from make_rows.py drops six ext_* rows and several notes that earlier lanes added by hand, so do not regenerate it until make_rows.py is synced.
- Full Totoro rescore (main Julia project, dc132ec95): 143 -> 154 rows, PASS 95 -> 106; no existing row changed status. scorecard-2026-12-06-with-drafts.csv was not rerun.

No tolerance, skip or package default was changed.

### 6 Dec (night-gllvm-1206n), batch B: 14 more second fixtures
- Same calls as the base row on a second dataset (sim_data.R SPEC3, seeds 232-242): fam_{nbinom1, tweedie, lognormal, truncated_poisson, betabinomial, zi_poisson, student_fixed_df, binomial_probit, binomial_cloglog, ordinal_logit, poisson_log_k2}_s2. fam_ordinal_logit_s2 keeps the base row tightened R control.
- fam_binomial_varying_trials (bin_ntv, seed 231): trials differ by unit (N in 2..10; y thinned hypergeometrically from Bin(10, p), so y ~ Bin(N_i, p) exactly). R weights = N, Julia per-cell N matrix.
- cov_nbinom2_offset (nb2_x) and cov_binomial_offset (bin_cloglog, cloglog link: R refuses offsets for logit/probit binomial): offset 0.3 * x1 as in cov_poisson_offset; Julia intercept SEs from confint(fit, Y; offset).
- All 14 PASS (max rel diff 4.8e-6 to 5.9e-5). Full Totoro rescore: 154 -> 168 rows, PASS 106 -> 120; no existing row changed status. rows.tsv lines appended by hand (S3 block also in make_rows.py).

No tolerance, skip or package default was changed.

### 6 Dec (night-gllvm-1206n), batch C: covariate rows on a second dataset, K = 2 for Binomial, NB2, Gamma
- cov_{poisson, binomial, nbinom2, ordinal, gaussian}_x_s2 (sim_data.R SPEC4, seeds 251-255, other covariate effects, including negative ones) and fam_{binomial_logit, nbinom2, gamma_log}_k2 (seeds 256-258, two latent axes). Same calls as the base rows.
- All 8 PASS. Full Totoro rescore: 168 -> 176 rows, PASS 120 -> 128; no existing row changed status.
- Question (same as fam_ordinal_probit_s2): cov_binomial_x_s2, cov_nbinom2_x_s2, fam_binomial_logit_k2 and fam_nbinom2_k2 use the tightened R nlminb control (CTL_TIGHT). With nlminb defaults all four FAIL narrowly (one quantity 1.1e-4 to 2.6e-4 off) and Julia logLik is higher by 1e-8 to 9e-8, so R stops short; with the control the logLiks agree to 1e-12 and the max rel diff is 2.4e-6 or less (cov_binomial_x_s2 shows 4e-3 relative on b.t3 = -0.00028, an absolute gap of 1e-6, inside the absolute floor). (rec) keep the tightened R driver control. Alt: nlminb defaults and four FAIL rows. Either way, the same R default-convergence gap may sit under other single-dataset PASS rows.

No tolerance, skip or package default was changed.

### 6 Dec (night-gllvm-1206n), batch D: structured rows on a second dataset
- phylo2 (seed 311): a second coalescent tree, 50 species, 5 traits, unit height. Rows str_phylo_latent_d1_s2, str_phylo_latent_unique_s2, str_phylo_indep_s2, str_phylo_dep_s2.
- gauss_rep_unbal (seed 312): 50 units with 1 to 6 replicates each (unbalanced groups). Rows str_dep_unit_gaussian_unbal, str_indep_unit_gaussian_unbal, str_latent_unique_unit_gaussian_unbal.
- kern2 (seed 313): kernel_latent with an exponential spatial kernel on 60 points (the base row uses a pedigree A). Row str_kernel_latent_s2.
- Same R and Julia calls as the base rows; the helpers take the dataset and file names instead of fixed ones. All 8 PASS with the default R control. Full Totoro rescore: 176 -> 184 rows, PASS 128 -> 136; no existing row changed status.

No tolerance, skip or package default was changed.

### 6 Dec (night-gllvm-1206n), batch E: method and extractor rows on a second dataset
- <row>_e2 runs the base row code unchanged on a data directory in which each base dataset (pois, gauss, gauss_k2, gauss_x, pois_x, pois_k2, ord_probit, bin_logit, bin_probit) is a symlink to a copy with the same shape and a new seed (sim_data.R SPEC5, seeds 261-269); every other file is the original. Helpers e2_dir / E2_MAP / E2_ROWS in rows_r.R and rows_jl.jl.
- 52 PASS ext_*/jonly_* rows were tried (the R-to-Julia bridge row was left out: it needs its own run_one.sh environment). 14 gave the same output as the base row (they read other datasets: phylo, temporal, kernel, fixed matrices), and ext_residuals / ext_simulate compare only a cell count, so those 16 were not added.
- 36 rows added, all PASS with the default R control (max rel diff up to 8e-5; ext_extract_latent_scores_e2 shows 3.9e-4 relative on a near-zero score, inside the absolute floor). Full Totoro rescore: 184 -> 220 rows, PASS 136 -> 172; no existing row changed status.

No tolerance, skip or package default was changed.

### 6 Dec (night-gllvm-1206n), batch F: every dataset with a second seed
- sim_data.R now ends with one block that reruns the whole script with every set.seed() seed shifted by 1000 into DATADIR/seed2 (99 files, same shapes, new draws). Every dataset above it is unchanged. <row>_seed2 runs the base row code on a data directory in which each file that also exists in seed2/ is replaced by that copy (seed2_dir in rows_r.R and rows_jl.jl).
- Added for the 13 PASS rows whose output batch E could not change (they read the phylo, temporal, cross-kernel, missing-predictor, lvx and conf fixtures) and for str_animal_latent and str_repeatability_twolevel.
- 13 PASS. 2 FAIL with a measured cause: str_repeatability_twolevel_seed2 and ext_extract_repeatability_seed2. Julia fit_twolevel_gaussian stops with every between-unit unique variance near 1e-16 (log scale, vanishing gradient) at logLik -986.999, and gllvmTMB reaches -986.895 (R sigma_eps is at its boundary, 9e-4, on both data sets, so this is not the str_twolevel_gaussian model difference). Julia reaches -986.895 from other starts. New draft GLLVModels.jl #1685 reruns from a reset variance; with it both rows PASS (1.3e-6). The rows stay FAIL on main.
- Full Totoro rescore: 220 -> 235 rows, PASS 172 -> 185, FAIL 5 -> 7; no existing row changed status.

No tolerance, skip or package default was changed.

### 6 Dec (night-gllvm-1206n), batch G: last single-dataset PASS family rows on the seed2 copy
- <row>_seed2 (batch F mechanism) for fam_gaussian_identity, fam_binomial_trials, fam_truncated_nbinom2, fam_delta_gamma, fam_delta_lognormal, fam_zi_binomial, cov_gaussian_pertrait_slope.
- 5 PASS. 2 FAIL, logLik equal on both sides (2e-10 or closer):
  - fam_truncated_nbinom2_seed2: d.phi.3 runs off to infinity in both fits (R 4.2e7, Julia 2.1e9), so it is not identified; the other dispersions, intercepts, SEs and Sigma agree. Same cause as the fam_zi_nbinom2 KNOWN_GAP. Question: (rec) list it in known_gaps.tsv with the same reason ("phi to infinity"). Alt: a scorecard rule that skips d.phi above 1e6 on both sides, as DF_SKIP does for d.df. Not done here (a KNOWN_GAP label is Shinichi's call).
  - fam_delta_gamma_seed2: estimates agree; the SE of intercept 2 differs by 8.6e-4 relative (0.081104 vs 0.081034); other SEs within 9e-5. Probably related to Julia's 5 extra zero-part intercepts (card Q-E4: R df 15, Julia 20). Not chased further.
- Full Totoro rescore: 235 -> 242 rows, PASS 185 -> 190, FAIL 7 -> 9; no existing row changed status.

No tolerance, skip or package default was changed.

### 7 Dec (day-gllvm-red-1207): two FAIL rows traced to a cause
- ext_isdm (Q1 above): measured, not guessed. gllvmTMB's default nlminb stops at max |grad| 6.5e-4 on this fixture; with rel.tol = 1e-14 R reaches max |grad| 7.6e-6, its logLik rises by 8e-9, and b.traitsp1_srcsurvey moves to within 2.8e-7 of Julia. Julia gives the same answer at g_tol 1e-6, 1e-8 and 1e-10. So R stopped short, as in Q-N2. The R driver now passes the same tightened control as str_phylo_latent_poisson (driver control, not a package default). Row PASS, max rel diff 2.2e-6.
  - Question: (rec) keep the tightened R driver control for this row, as for the Q-N2 rows. Alt: revert to the default control and keep the row FAIL with this cause in its note.
- fam_delta_gamma_seed2: not the Q-E4 parameter count. One site (114) is where Fisher scoring does not converge, and the Newton stage's relaxed exit kept the previous iterate whenever a rounding-level step lowered q, so the mode was 4e-9 to 4e-8 off and the Laplace objective jagged at 1.6e-9. The central-difference Hessian in confint picks that up (beta[2] SE 0.081034 vs 0.081104). Julia fix in draft #1686 (head 7aaa62f2c) with a regression test that fails on main. With #1686 the row PASSes (4.3e-5); on main it stays FAIL.
- Full Totoro rescore on main (scorecard-2026-12-07.csv): see the counts in the #1657 body.

No tolerance, skip or package default was changed.

### 7 Dec evening (eve-gllvm-1207): rulings applied
Shinichi accepted every (rec) on card Q-N1 to Q-N4, Q-R1 and Q-E2 to Q-E4 (relayed 7 Dec, 4:31 PM MT).
- Q-N2 (tightened R nlminb control on fam_ordinal_probit_s2, cov_binomial_x_s2, cov_nbinom2_x_s2, fam_binomial_logit_k2, fam_nbinom2_k2): decided, keep the driver control. No gllvmTMB default changes. Nothing to change here.
- Q-R1 (ext_isdm tightened R driver control): decided, keep. Nothing to change here.
- Q-N4: fam_truncated_nbinom2_seed2 is now in known_gaps.tsv ("phi to infinity", as fam_zi_nbinom2). scorecard-2026-12-07.csv recomputed by compare.py from the same full Totoro outputs as the morning rescore (no refits): only this row changed, FAIL -> KNOWN_GAP (max rel diff 0.98, unchanged). Counts PASS 191, FAIL 7, KNOWN_GAP 2.
- Q-N1 (keyword guard reads `fixed_effect_priors` as a keyword): guard fix in its own draft, GLLVModels.jl #1691. This branch needs no change; its guard check should go green on a rerun once the fix is on main.
- Q-E2 (ext_rotate_loadings): Julia draft GLLVModels.jl #1692 sets the varimax default stopping tolerance to 1e-5 (as stats::varimax) and matches stats::promax column scaling (a second difference found while checking promax). Julia side of the row rerun on #1692 against the morning R output: worst difference 4.6e-2 (promax) on main, 2.05e-4 with #1692 (var.L.2.2 = 0.0617, 1.3e-5 absolute; every rotated loading within 1.7e-5 absolute). Still FAIL by a small margin: varimax at eps 1e-5 passes small differences in the unrotated loadings through to the rotated ones. Main scorecard unchanged (the row is FAIL on main either way). Question on the card.
- Q-E3: GLLVModels.jl #1693 puts the tmbprofile_wrapper estimate on the scale of its bounds. ext_tmbprofile_wrapper compares only the bounds, so no row changes.

No tolerance, skip or package default was changed.

### 7 Dec night (gllvm-rows-1207n): Cursor pin rows rescored (Shinichi, 7 Dec)
Shinichi ruled on Cursor drafts #1673, #1674, #1669, #1671 and #1679 (handed over by Cursor). This scorecard has no MATCH or PARTIAL status, so the rulings go into the row notes:
- miss_VP_gr (#1673): MATCH. The spde marker is part of this row (#1673 exports VP, gr, phylo_rr, phylo_latent, phylo_indep, spde and spatial_indep).
- miss_spatial (#1674): MATCH, for spatial_latent (Gaussian, d = 1, unique = false). spatial_indep, spatial_dep and spatial_scalar are still absent.
- miss_gllvmTMB_wide (#1669): PARTIAL (weights deferred).
- miss_miss_control (#1671, disp_group) and miss_fixed_effect_priors (#1679, AGHQ + priors): PARTIAL (deferred). miss_fixed_effect_priors keeps its own driver against #1677.
- Main view: no status changes. The drafts are not on main, so all five rows stay MISSING_IN_JULIA there. scorecard-2026-12-07.csv was recomputed by compare.py from the same full Totoro outputs (no refits). Only these five notes changed. Counts are still PASS 191, FAIL 7, KNOWN_GAP 2.
- Draft view: miss_VP_gr and miss_spatial count as PASS once #1673 and #1674 are installed. This is on the strength of Cursors R-fixture pins in those PRs Julia tests, not a driver in this scorecard. The draft view CSV was not regenerated.

No tolerance, skip or package default was changed.

### 8 Dec morning (day-1208): Q-EV1 staged, not applied
Shinichi ruled Q-EV1 (7 Dec 7:39 PM, relayed 8 Dec 5:55 AM): mark ext_rotate_loadings KNOWN_GAP, note "varimax eps 1e-5 start sensitivity, loadings within 1.7e-5 absolute", once #1692 lands.
- #1692 is not merged yet. On main the row fails at 4.6e-2 (promax column scaling), which is a different difference from the accepted gap. Putting the row in known_gaps.tsv now would make compare.py relabel that main FAIL as KNOWN_GAP.
- So the line is staged in known_gaps_pending.tsv, which compare.py does not read. When #1692 is on main, move the line to known_gaps.tsv (row_id and reason columns) and rerun compare.py on the scorecard outputs. The row then reads KNOWN_GAP (2.05e-4 with #1692), and the counts become PASS 191, FAIL 6, KNOWN_GAP 3.
- Main view now: unchanged at PASS 191, FAIL 7, KNOWN_GAP 2. No CSV was regenerated.

No tolerance, skip or package default was changed.

## 17 Dec 2026: scorecard labels decided (Shinichi, 6:49 AM MT, via Brian in the Engine team; design approval, not a merge)

Applied by Antigravity (lane antigravity-scorecard-labels-1217) on the committed 16 Dec scorecard (`scorecard-2026-12-16.csv`, `SUMMARY.md` regenerated with `summarize.py`). No re-run, no tolerance, driver or package change.

- `str_twolevel_gaussian`: FAIL -> **KNOWN_GAP**, added to `known_gaps.tsv`. This supersedes the 4 Dec "stays FAIL" entry above: same cause (R-only `d.sigma_eps` on the boundary, 8.4e-4; Julia fixes it at 0; logLik and every shared quantity agree), now accepted as a known gap.
- `fam_delta_beta`: ERROR_R -> **REFUSED_IN_R** (new status). gllvmTMB has no Beta delta family, so R refuses with "Unsupported delta family: binomial/Beta" and no valid R comparator exists. REFUSED_IN_R did not exist before. It was added in the least invasive way, mirroring KNOWN_GAP: a new `refused_in_r.tsv` (row_id, reason), and `compare.py` relabels a listed row only when it comes out `ERROR_R` (a row that R starts fitting reverts to its own status). `summarize.py` lists REFUSED_IN_R rows in their own section; they are not red and are in neither the PASS nor the FAIL count.
- `ft_make_mesh` is a DRModels.jl scorecard row (#1689), not a row here, so it was applied there. This scorecard's `miss_make_mesh` (EXISTS_ONLY) is unchanged.

Totals (136 rows): before PASS 72, FAIL 3, KNOWN_GAP 1, ERROR_R 1; after PASS 72, FAIL 2, KNOWN_GAP 2, REFUSED_IN_R 1, ERROR_R 0. PASS share among PASS+FAIL rows 96.0% (72/75) -> 97.3% (72/74). Other statuses unchanged (NOT_RUN 16, MISSING_IN_R 16, MISSING_IN_JULIA 13, EXISTS_ONLY 13, REFUSED_BOTH 1).

### 22 Dec (scorecard-final): one table for all drivers, full rescore
Run: `scorecard-2026-12-22.csv`, 249 rows, gllvmTMB 72c6844db (`GLLVM_R_PIN=72c6844db`), GLLVModels.jl with open PR 2065 merged. PASS 198, FAIL 11, NOT_RUN 2, KNOWN_GAP 2, ERROR_R 1, REFUSED_BOTH 1, MISSING_IN_JULIA 17, MISSING_IN_R 10, EXISTS_ONLY 7.
- This entry replaces the NOT_RUN reasons given above (4 Dec) for ext_slope_sd_ci, ext_diagnose_kernel_separability and ext_predict_cross_covariance. All three have a common model or input and PASS.
- ext_extract_cross_correlations stays NOT_RUN: Julia cannot fit a multinomial trait that shares latent factors with other traits. ext_extract_cross_correlations_formula tests the formula alone, on the covariance that R fitted.
- ext_profile_phylo_signal stays NOT_RUN: the two packages put the phylogenetic SD on different things (one per species in Julia, one per trait in R).
- ext_profile_ci_total_variance is new and FAILs on both datasets. The fits agree; the 95% bounds do not. Checked against exact profile bounds computed separately: Julia's lower bounds for traits 2 and 4 are 1.8% to 10% too high, and they change when Julia runs with `--check-bounds=yes`. R's bounds are a penalty approximation, 0.05% to 0.7% from exact. All 16 exact bounds are outside the limit when compared with R, so repairing Julia alone will not make this row PASS. A rule for this row is an open decision.
- compare.py: every log-likelihood key now has the logLik limit, and disagreeing converged flags are a FAIL. The flag rule turns three second-dataset rows from PASS to FAIL: fam_ordinal_logit_s2, cov_binomial_x_s2 and fam_nbinom2_k2. R's optimiser stops with "false convergence" or "singular convergence" there and Julia reports convergence; every compared number agrees.
- str_latent_unique_unit_gaussian and other rows with a refused `vcov`: the note used to say that the driver does not request standard errors. The driver asks and Julia refuses; the note now says so. This also corrects the 5 Dec sentence "Julia SEs are not requested".

No tolerance was loosened and no package default was changed.

### 25 Dec (item 9 of the 25 December decisions): one folder, and a fresh run
The records of #1649 (3, 4, 15 and 16 December, the export check, the labels of 17 December) and those of the 22 December branch (5, 6, 7 and 22 December, five-row script, `test_compare.py`) are joined here. The code of open PR 2065 that the 22 December branch carried is not taken.
- Two runs were made on 4 December. The first is `scorecard-2026-12-04.csv`; the later one is `scorecard-2026-12-04-1253.csv`.
- `str_twolevel_gaussian` is KNOWN_GAP and `fam_delta_beta` is REFUSED_IN_R, as decided on 17 December. The 22 December record did not have these two labels yet.
- `ext_rotate_loadings` moves from `known_gaps_pending.tsv` to `known_gaps.tsv`, as ruled on 7 December, because #1692 is merged. It comes out at 2.05e-4, the size named in that ruling.

Run: `scorecard-2026-12-25.csv`, 249 rows, gllvmTMB 72c6844db (the build of 22 December), GLLVModels.jl 8fc27f7547 (six merged pull requests, batch L, #1607, #1968, #1653 and #1279), Julia 1.13.1, data identical to 22 December. PASS 201, FAIL 7, KNOWN_GAP 4, REFUSED_IN_R 1, HARNESS_ERROR 2, NOT_RUN 2, REFUSED_BOTH 1, MISSING_IN_JULIA 8, MISSING_IN_R 10, EXISTS_ONLY 13.

Two Julia calls in `rows_jl.jl` were out of date. They were corrected and those three rows were run again in Julia:
- `ext_profile_targets_tmbprofile` and `_e2`: since commit b42a6cf0b4 (merged after the 22 December run) the estimate for `sigma_eps` is on the SD scale; R reports its log. The driver now takes the log. Without that the rows read FAIL at 1.6 and 1.7.
- `miss_fixed_effect_priors`: the priors now go through the formula call `gllvm(...; fixed_effect_priors = ...)`. The old call was refused.

Changes from 22 December:
- FAIL to PASS: `ext_extract_repeatability_seed2`, `str_repeatability_twolevel_seed2`, `fam_delta_gamma_seed2`.
- MISSING_IN_JULIA to PASS: `miss_fixed_effect_priors`, `miss_plot_Sigma`.
- MISSING_IN_JULIA to FAIL: `miss_categorical`. Every number agrees (worst 7.3e-6); R's optimiser reports no convergence and Julia's does.
- MISSING_IN_JULIA to EXISTS_ONLY: `miss_ridge_path`, `miss_miss_control`, `miss_make_mesh`, `miss_pedigree`, `miss_meta_V`, `miss_spatial`. The names are now exported; no value is compared.
- PASS to HARNESS_ERROR: `ext_slope_sd_ci` and `ext_slope_sd_ci_seed2`. They call `fit_per_trait_random_slope_gaussian`, which exists only in open PR 2065. This is not a change in the package.
- Still FAIL: `ext_profile_ci_total_variance` and its second dataset, now at 3.8e-3 and 7.3e-3 (8.6e-2 and 9.1e-2 before). The Julia bounds were repaired on 22 December; the rest is R's approximation, as described above.

No tolerance was loosened and no package default was changed. Later changes to `src/` are not covered by this run.
