# gllvmTMB (R) vs GLLVModels.jl (Julia) parity scorecard

Pair `gllvm`; 136 rows; PASS = 44 (32.4% of all rows; 80.0% among the 55 PASS+FAIL rows). EXISTS_ONLY rows (20) only check that the feature runs, compare no values and are not counted as PASS. KNOWN_GAP rows (1) are FAIL rows with a documented cause (see below); they are reported separately and are in neither the PASS nor the FAIL count.

## Status counts

| status | rows |
|---|---|
| PASS | 44 |
| NOT_RUN | 21 |
| EXISTS_ONLY | 20 |
| MISSING_IN_JULIA | 17 |
| MISSING_IN_R | 16 |
| FAIL | 11 |
| HARNESS_ERROR | 4 |
| ERROR_R | 1 |
| KNOWN_GAP | 1 |
| REFUSED_BOTH | 1 |

## Method

Each `fit` row simulates ONE dataset in R with a fixed seed (`sim_data.R`), writes a CSV, fits it with the public `gllvmTMB()` call in R and with the matching GLLVModels.jl fitter, and compares: logLik (only when both sides use the same integration rule; all non-Gaussian rows are Laplace vs Laplace, Gaussian rows exact), trait intercepts, covariate effects, standard errors, dispersion-type parameters (explicit name mapping in `rows_r.R` / `rows_jl.jl`), and the implied covariance Lambda Lambda' (+ unique/diag parts).
Factor-analytic latent variables are identified only up to rotation and sign, so loadings are NEVER compared directly: only rotation-invariant quantities (implied covariance/correlation matrices LL'+Psi, communalities, fixed effects, logLik) are.
Tolerance: |a-b| <= 1e-6 + 1e-4*max(|a|,|b|) for coefficients, SEs, covariance entries and dispersions; logLik uses 1e-6 + 1e-6*max(|a|,|b|). `max_rel_diff` is the largest relative difference over the compared quantities; `quantity` names the worst one for a FAIL.
Many FAILs here are a near-zero intercept or covariance entry that differs by 1e-4 to 1e-3 (relative) while logLik agrees to 1e-9 or better, i.e. optimiser-tolerance noise on a flat likelihood, not a different model. Treat `max_rel_diff` < 2e-3 with matching logLik as low severity.
A FAIL whose `quantity` starts with `keyset(...)` means one side reported a coefficient, dispersion or covariance entry that the other side did not (same rule as the DRModels.jl scorecard, `coefset`); every quantity both sides reported was within tolerance. These rows were PASS in an earlier version of this scorecard that silently skipped one-sided keys.
`EXISTS_ONLY` = the row only checks that the feature runs; no value is compared, so it is not a PASS (same definition as the DRModels.jl scorecard). `HARNESS_ERROR` = the Julia call raised a MethodError/UndefVarError, or was audited by hand as a wrong call shape (e.g. a method that needs a confirmatory fit): a defect in this scorecard's driver to triage, never a stated Julia refusal.
`NOT_RUN` rows are documented R exports that have a Julia counterpart but for which no numeric driver was written within the job window (existence only, NOT evidence of parity). `MISSING_IN_JULIA` / `MISSING_IN_R` are based on reading the NAMESPACE/pkgdown reference and Julia exports.
3 Dec PM decisions (approved by Shinichi, scorecard only, no package change): (1) coefficients, SEs, covariance entries and dispersions with max(|a|,|b|) < 0.05 get an absolute tolerance floor of 1e-4, so a near-zero entry is not failed on relative noise; logLik is unchanged. (2) Documented skip: `d.df.*` quantities above about 1e3 on either side are not compared (`fam_student_est_df`: at the Gaussian limit the likelihood is flat in the degrees of freedom, so df is not identified; R gives 5.9e7, Julia 1.8e10). This is a scorecard skip recorded in the row notes, not a package skip. The row's other quantities are still compared; it stays FAIL because Julia reports no SE for an estimated nu (`se_missing`), a reason the old df mismatch had hidden.
`KNOWN_GAP` = a FAIL row listed with a one-line reason in `known_gaps.tsv` (see README.md); `compare.py` relabels it, nothing else changes: no tolerance, driver or package change.
`linked` holds keyword-matched OPEN issues/PRs (candidates, not verified; no issue was filed).

## Top red rows by user impact

| # | row | status | quantity | max_rel_diff | note |
|---|---|---|---|---|---|
| 1 | `str_phylo_latent_poisson` (phylo_latent non-Gaussian) | MISSING_IN_JULIA |  |  | no Julia equivalent found |
| 2 | `fam_delta_beta` (hurdle Bernoulli x Beta) | ERROR_R |  |  | R refuses delta_beta in this version if error shown; Unsupported delta family: "binomial/Beta". → Use `delta_l |
| 3 | `cov_gaussian_weights` (likelihood weights) | REFUSED_BOTH |  |  | R refuses logLik for non-unit weights; R: `logLik()` is undefined for this non-unit weighted objective. ℹ The  |
| 4 | `fam_truncated_nbinom1` (zero-truncated NB1) | MISSING_IN_JULIA |  |  | no Julia family; R call refused/unsupported in this version; no Julia equivalent found; R call also failed: Un |
| 5 | `str_phylo_dep` (phylo_dep) | FAIL | keyset(R-only=['d.sigma_eps'];J-only=[]) | 1.36e-05 | Julia kernel_dep on the phylogenetic vcv; fit_phylo_dep_gllvm is a row-relatedness model |
| 6 | `str_phylo_indep` (phylo_indep) | FAIL | keyset(R-only=['d.sigma_eps'];J-only=[]) | 6.12e-06 | Julia kernel_indep on the phylogenetic vcv |
| 7 | `str_phylo_latent_d1` (phylo_latent d=1 (tree)) | FAIL | keyset(R-only=['d.sigma_eps'];J-only=[]) | 3.64e-06 |  |
| 8 | `str_phylo_latent_unique` (phylo_latent d=1 unique=TRUE) | FAIL | keyset(R-only=['d.sigma_eps'];J-only=[]) | 2.07e-05 |  |
| 9 | `str_twolevel_gaussian` (between + within tiers (unique at both)) | FAIL | keyset(R-only=['b.t1', 'b.t2', 'b.t3', 'b.t4'];J-only=[]) | 6.41e-06 |  |
| 10 | `fam_ordinal_logit` (per-trait cutpoints) | FAIL | Sigma:S.1.2 | 0.000152 |  |

## KNOWN_GAP rows

Known, accepted gaps (Shinichi, 3 Dec 4:58 PM): not chased further, not red, not counted as FAIL. The row, its worst quantity and its numbers stay in the CSV. If a listed row stops failing it reverts to its own status.

| row | quantity | max_rel_diff | reason |
|---|---|---|---|
| `fam_zi_nbinom2` | dispersion:d.phi.1 | 0.909 | phi to infinity: NB2 dispersion d.phi.1 runs off to infinity in both fits (R 9.4e6, Julia 8.5e5), so it is not identified; the other four dispersions and logLik agree |

## How to re-run

```
cd docs/dev-log/parity-scorecard
GLLVM_R_LIB=/path/to/Rlib JL_PROJECT=/path/to/GLLVModels.jl NPROC=40 ./run_scorecard.sh
# optional: refresh candidate issue links
python3 link_issues.py scorecard-<date>.csv linked.tsv && python3 compare.py rows.tsv work/out scorecard-<date>.csv linked.tsv
```

Requires R with gllvmTMB (+ ape), Julia with the GLLVModels.jl project instantiated, python3. `rows.tsv` is generated by `make_rows.py`. One process per row and language, 600 s cap (status TIMEOUT).
