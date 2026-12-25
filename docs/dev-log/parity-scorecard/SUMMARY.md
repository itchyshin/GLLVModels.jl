# gllvmTMB (R) vs GLLVModels.jl (Julia) parity scorecard

Pair `gllvm`; 249 rows; PASS = 198 (79.5% of all rows; 94.7% among the 209 PASS+FAIL rows). EXISTS_ONLY rows (7) only check that the feature runs, compare no values and are not counted as PASS. KNOWN_GAP rows (2) are FAIL rows with a documented cause (see below); they are reported separately and are in neither the PASS nor the FAIL count.

## Status counts

| status | rows |
|---|---|
| PASS | 198 |
| MISSING_IN_JULIA | 17 |
| FAIL | 11 |
| MISSING_IN_R | 10 |
| EXISTS_ONLY | 7 |
| KNOWN_GAP | 2 |
| NOT_RUN | 2 |
| ERROR_R | 1 |
| REFUSED_BOTH | 1 |

## Method

Each `fit` row simulates ONE dataset in R with a fixed seed (`sim_data.R`), writes a CSV, fits it with the public `gllvmTMB()` call in R and with the matching GLLVModels.jl fitter, and compares: logLik (only when both sides use the same integration rule; all non-Gaussian rows are Laplace vs Laplace, Gaussian rows exact), trait intercepts, covariate effects, standard errors, dispersion-type parameters (explicit name mapping in `rows_r.R` / `rows_jl.jl`), and the implied covariance Lambda Lambda' (+ unique/diag parts).
Factor-analytic latent variables are identified only up to rotation and sign, so loadings are NEVER compared directly: only rotation-invariant quantities (implied covariance/correlation matrices LL'+Psi, communalities, fixed effects, logLik) are.
Tolerance: |a-b| <= 1e-6 + 1e-4*max(|a|,|b|) for coefficients, SEs, covariance entries and dispersions; logLik uses 1e-6 + 1e-6*max(|a|,|b|). `max_rel_diff` is the largest relative difference over the compared quantities; `quantity` names the worst one for a FAIL.
Many FAILs here are a near-zero intercept or covariance entry that differs by 1e-4 to 1e-3 (relative) while logLik agrees to 1e-9 or better, i.e. optimiser-tolerance noise on a flat likelihood, not a different model. Treat `max_rel_diff` < 2e-3 with matching logLik as low severity.
A FAIL whose `quantity` starts with `keyset(...)` means one side reported a coefficient, dispersion or covariance entry that the other side did not (same rule as the DRModels.jl scorecard, `coefset`); every quantity both sides reported was within tolerance. These rows were PASS in an earlier version of this scorecard that silently skipped one-sided keys.
`EXISTS_ONLY` = the row only checks that the feature runs; no value is compared, so it is not a PASS (same definition as the DRModels.jl scorecard). `HARNESS_ERROR` = the Julia call raised a MethodError/UndefVarError, or was audited by hand as a wrong call shape (e.g. a method that needs a confirmatory fit): a defect in this scorecard's driver to triage, never a stated Julia refusal.
`NOT_RUN` rows are documented R exports that have a Julia counterpart but for which no numeric driver was written within the job window (existence only, NOT evidence of parity). `MISSING_IN_JULIA` / `MISSING_IN_R` are based on reading the NAMESPACE/pkgdown reference and Julia exports.
3 Dec PM decisions (approved by Shinichi, scorecard only, no package change): (1) coefficients, SEs, covariance entries and dispersions with max(|a|,|b|) < 0.05 get an absolute tolerance floor of 1e-4, so a near-zero entry is not failed on relative noise; logLik is unchanged. (2) Documented skip: `d.df.*` quantities above about 1e3 on either side are not compared (`fam_student_est_df`: at the Gaussian limit the likelihood is flat in the degrees of freedom, so df is not identified; both sides give more than 1e7). This is a scorecard skip recorded in the row notes, not a package skip. The row's other quantities are still compared; it FAILs only because the converged flags disagree (R converged, Julia not); the standard errors are compared and agree.
`KNOWN_GAP` = a FAIL row listed with a one-line reason in `known_gaps.tsv` (see README.md); `compare.py` relabels it, nothing else changes: no tolerance, driver or package change.
`linked` holds keyword-matched OPEN issues/PRs (candidates, not verified; no issue was filed).

## Top red rows by user impact

| # | row | status | quantity | max_rel_diff | note |
|---|---|---|---|---|---|
| 1 | `ext_profile_ci_total_variance` (profile_ci_total_variance) | FAIL | other:lo.95.4 | 0.0864 | numeric: total variance and its 95% profile bounds for 4 traits, with logLik and intercepts; 200 units, one ro |
| 2 | `ext_profile_ci_total_variance_seed2` (profile_ci_total_variance) | FAIL | other:lo.95.4 | 0.0908 | second fixture of ext_profile_ci_total_variance: same code on a second dataset (seed 902, DATADIR/seed2) |
| 3 | `ext_rotate_loadings` (rotate_loadings (varimax, promax)) | FAIL | other:pro.L.2.1 | 0.0463 | numeric: Gaussian K=2 fit (gauss_k2); compares logLik and the rotated unit-level loadings for varimax and prom |
| 4 | `fam_delta_beta` (hurdle Bernoulli x Beta) | ERROR_R |  |  | R refuses delta_beta in this version if error shown; Unsupported delta family: "binomial/Beta". → Use `delta_l |
| 5 | `fam_nbinom2_k2` (per-trait phi, latent d=2 (seed 257, p=6, n=250)) | FAIL | conv(R=0;Julia=1) | 1.61e-06 | second fixture of fam_nbinom2 with two latent axes; convergence flags disagree: R=0, Julia=1 |
| 6 | `cov_binomial_x_s2` (shared covariate x1, second dataset (seed 252, gamma 0.7)) | FAIL | conv(R=0;Julia=1) | 0.00409 | second fixture of cov_binomial_x; convergence flags disagree: R=0, Julia=1; Julia note:  GllvmCovFit |
| 7 | `cov_gaussian_weights` (likelihood weights) | REFUSED_BOTH |  |  | R refuses logLik for non-unit weights; R: `logLik()` is undefined for this non-unit weighted objective. ℹ The  |
| 8 | `fam_truncated_nbinom1` (zero-truncated NB1) | MISSING_IN_JULIA |  |  | no Julia family; R call refused/unsupported in this version; no Julia equivalent found; R call also failed: Un |
| 9 | `str_twolevel_gaussian` (between + within tiers (unique at both)) | FAIL | keyset(R-only=['d.sigma_eps'];J-only=[]) | 6.41e-06 | model difference (kept FAIL): R also estimates an observation-level sigma_eps (d.sigma_eps, boundary 8.4e-4; n |
| 10 | `fam_ordinal_logit_s2` (per-trait cutpoints, second dataset (seed 241, p=6)) | FAIL | conv(R=0;Julia=1) | 4.8e-06 | second fixture of fam_ordinal_logit; convergence flags disagree: R=0, Julia=1 |

## REFUSED_IN_R rows

R refuses the model by design and no valid R comparator exists (Shinichi, 17 Dec 2026 6:49 AM MT). Listed in `refused_in_r.tsv`; `compare.py` relabels an `ERROR_R` row, nothing else changes. Not red, and in neither the PASS nor the FAIL count. If R starts fitting the row it reverts to its own status.

| row | reason |
|---|---|

## KNOWN_GAP rows

Known, accepted gaps (Shinichi, 3 Dec 4:58 PM): not chased further, not red, not counted as FAIL. The row, its worst quantity and its numbers stay in the CSV. If a listed row stops failing it reverts to its own status.

| row | quantity | max_rel_diff | reason |
|---|---|---|---|
| `fam_zi_nbinom2` | dispersion:d.phi.1 | 0.854 | phi to infinity: NB2 dispersion d.phi.1 runs off to infinity in both fits (R 9.4e6, Julia 8.5e5), so it is not identified; the other four dispersions and logLik agree |
| `fam_truncated_nbinom2_seed2` | dispersion:d.phi.3 | 0.98 | phi to infinity: NB2 dispersion d.phi.3 runs off to infinity in both fits (R 4.2e7, Julia 2.1e9), so it is not identified; logLik, intercepts, SEs and Sigma agree |

## How to re-run

```
cd docs/dev-log/parity-scorecard
GLLVM_R_LIB=/path/to/Rlib JL_PROJECT=/path/to/GLLVModels.jl NPROC=40 ./run_scorecard.sh
# optional: refresh candidate issue links
python3 link_issues.py scorecard-<date>.csv linked.tsv && python3 compare.py rows.tsv work/out scorecard-<date>.csv linked.tsv
```

Requires R with gllvmTMB (+ ape), Julia with the GLLVModels.jl project instantiated, python3. `rows.tsv` is generated by `make_rows.py`. One process per row and language, 600 s cap (status TIMEOUT).
