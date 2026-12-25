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
## 17 Dec 2026: scorecard labels decided (Shinichi, 6:49 AM MT, via Brian in the Engine team; design approval, not a merge)

Applied by Antigravity (lane antigravity-scorecard-labels-1217) on the committed 16 Dec scorecard (`scorecard-2026-12-16.csv`, `SUMMARY.md` regenerated with `summarize.py`). No re-run, no tolerance, driver or package change.

- `str_twolevel_gaussian`: FAIL -> **KNOWN_GAP**, added to `known_gaps.tsv`. This supersedes the 4 Dec "stays FAIL" entry above: same cause (R-only `d.sigma_eps` on the boundary, 8.4e-4; Julia fixes it at 0; logLik and every shared quantity agree), now accepted as a known gap.
- `fam_delta_beta`: ERROR_R -> **REFUSED_IN_R** (new status). gllvmTMB has no Beta delta family, so R refuses with "Unsupported delta family: binomial/Beta" and no valid R comparator exists. REFUSED_IN_R did not exist before. It was added in the least invasive way, mirroring KNOWN_GAP: a new `refused_in_r.tsv` (row_id, reason), and `compare.py` relabels a listed row only when it comes out `ERROR_R` (a row that R starts fitting reverts to its own status). `summarize.py` lists REFUSED_IN_R rows in their own section; they are not red and are in neither the PASS nor the FAIL count.
- `ft_make_mesh` is a DRModels.jl scorecard row (#1689), not a row here, so it was applied there. This scorecard's `miss_make_mesh` (EXISTS_ONLY) is unchanged.

Totals (136 rows): before PASS 72, FAIL 3, KNOWN_GAP 1, ERROR_R 1; after PASS 72, FAIL 2, KNOWN_GAP 2, REFUSED_IN_R 1, ERROR_R 0. PASS share among PASS+FAIL rows 96.0% (72/75) -> 97.3% (72/74). Other statuses unchanged (NOT_RUN 16, MISSING_IN_R 16, MISSING_IN_JULIA 13, EXISTS_ONLY 13, REFUSED_BOTH 1).
