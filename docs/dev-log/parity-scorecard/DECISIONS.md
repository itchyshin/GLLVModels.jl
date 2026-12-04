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

## Earlier decisions already in the repo (for reference)
- `fam_zi_nbinom2` is `KNOWN_GAP` (3 Dec 4:58 PM): see `known_gaps.tsv`.
- Absolute floor 1e-4 below 0.05, and a documented skip of `d.df` above 1e3 (3 Dec PM decisions): see `compare.py`.
