#!/usr/bin/env python3
"""summarize.py <scorecard.csv> <SUMMARY.md> : counts, % PASS, top-10 red rows by user-impact weight."""
import sys, csv
from collections import Counter
rows = list(csv.DictReader(open(sys.argv[1])))
c = Counter(r["status"] for r in rows); n = len(rows)
pf = c["PASS"] + c["FAIL"]  # rows where both sides ran a numeric comparison
W = [("fam_gaussian", 10), ("fam_poisson", 10), ("fam_binomial", 9), ("fam_nbinom2", 9), ("fam_beta", 7), ("fam_gamma", 7), ("fam_ordinal", 7), ("cov_", 8), ("str_phylo", 8),
     ("str_twolevel", 8), ("str_", 6), ("fam_zi", 6), ("fam_delta", 6), ("fam_tweedie", 5), ("fam_student", 5), ("fam_truncated", 4), ("fam_censored", 4), ("fam_betabin", 5), ("fam_", 4)]
def w(r):
    for p, v in W:
        if r["row_id"].startswith(p): return v
    return 3
sev = {"ERROR_JULIA": 3, "HARNESS_ERROR": 2, "ERROR_R": 2, "TIMEOUT": 3, "FAIL": 1, "REFUSED_BOTH": 1, "MISSING_IN_JULIA": 2}
red = [r for r in rows if r["status"] in sev]
def key(r):
    try: d = float(r["max_rel_diff"])
    except Exception: d = 0
    return (-(w(r) * sev[r["status"]] + (60 if d > 1e-2 else 0)), r["row_id"])
red.sort(key=key)
L = ["# gllvmTMB (R) vs GLLVModels.jl (Julia) parity scorecard", "",
     f"Pair `gllvm`; {n} rows; PASS = {c['PASS']} ({100*c['PASS']/n:.1f}% of all rows; {100*c['PASS']/max(1,pf):.1f}% among the {pf} PASS+FAIL rows). EXISTS_ONLY rows ({c['EXISTS_ONLY']}) only check that the feature runs or that its name is exported, compare no values and are not counted as PASS. KNOWN_GAP rows ({c['KNOWN_GAP']}) are FAIL rows with a documented cause (see below); they are reported separately and are in neither the PASS nor the FAIL count.", "",
     "## Status counts", "", "| status | rows |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(c.items(), key=lambda x: -x[1])] + ["",
     "## Method", "",
     "Each `fit` row simulates ONE dataset in R with a fixed seed (`sim_data.R`), writes a CSV, fits it with the public `gllvmTMB()` call in R and with the matching GLLVModels.jl fitter, and compares: logLik (only when both sides use the same integration rule; all non-Gaussian rows are Laplace vs Laplace, Gaussian rows exact), trait intercepts, covariate effects, standard errors, dispersion-type parameters (explicit name mapping in `rows_r.R` / `rows_jl.jl`), and the implied covariance Lambda Lambda' (+ unique/diag parts).",
     "Factor-analytic latent variables are identified only up to rotation and sign, so loadings are NEVER compared directly: only rotation-invariant quantities (implied covariance/correlation matrices LL'+Psi, communalities, fixed effects, logLik) are.",
     "Tolerance: |a-b| <= 1e-6 + 1e-4*max(|a|,|b|) for coefficients, SEs, covariance entries and dispersions; logLik uses 1e-6 + 1e-6*max(|a|,|b|). `max_rel_diff` is the largest relative difference over the compared quantities; `quantity` names the worst one for a FAIL.",
     "In the early runs many FAILs were a near-zero intercept or covariance entry that differs by 1e-4 to 1e-3 (relative) while logLik agrees to 1e-9 or better, i.e. optimiser-tolerance noise on a flat likelihood, not a different model. Treat `max_rel_diff` < 2e-3 with matching logLik as low severity.",
     "A FAIL whose `quantity` starts with `keyset(...)` means one side reported a coefficient, dispersion or covariance entry that the other side did not (same rule as the DRModels.jl scorecard, `coefset`); every quantity both sides reported was within tolerance. These rows were PASS in an earlier version of this scorecard that silently skipped one-sided keys.",
     "`EXISTS_ONLY` = the row only checks that the feature runs, or (rows of kind `export_check_jl`) that its Julia name is exported; no value is compared, so it is not a PASS (same definition as the DRModels.jl scorecard). `HARNESS_ERROR` = the Julia call raised a MethodError/UndefVarError, or was audited by hand as a wrong call shape (e.g. a method that needs a confirmatory fit): a defect in this scorecard's driver to triage, never a stated Julia refusal.",
     "`NOT_RUN` rows are documented R exports that have a Julia counterpart but for which no numeric driver was written within the job window (existence only, NOT evidence of parity). `MISSING_IN_JULIA` / `MISSING_IN_R` are based on reading the NAMESPACE/pkgdown reference and Julia exports.",
     "3 Dec PM decisions (approved by Shinichi, scorecard only, no package change): (1) coefficients, SEs, covariance entries and dispersions with max(|a|,|b|) < 0.05 get an absolute tolerance floor of 1e-4, so a near-zero entry is not failed on relative noise; logLik is unchanged. (2) Documented skip: `d.df.*` quantities above about 1e3 on either side are not compared (`fam_student_est_df`: at the Gaussian limit the likelihood is flat in the degrees of freedom, so df is not identified; both sides give more than 1e7). This is a scorecard skip recorded in the row notes, not a package skip. The row's other quantities are still compared; it FAILs only because the converged flags disagree (R converged, Julia not); the standard errors are compared and agree.",
     "`KNOWN_GAP` = a FAIL row listed with a one-line reason in `known_gaps.tsv` (see README.md); `compare.py` relabels it, nothing else changes: no tolerance, driver or package change.",
     "`linked` holds issues and PRs matched by keyword in early December (candidates, not verified; some are closed now).", "",
     "## Top red rows by user impact", "", "| # | row | status | quantity | max_rel_diff | note |", "|---|---|---|---|---|---|"]
for i, r in enumerate(red[:10], 1):
    L.append(f"| {i} | `{r['row_id']}` ({r['feature']}) | {r['status']} | {r['quantity']} | {r['max_rel_diff']} | {r['notes'][:110].replace('|', '/')} |")
L += ["", "## REFUSED_IN_R rows", "", "R refuses the call by design and no valid R comparator exists. Shinichi approved this status on 17 Dec 2026; each reason says who applied the label. Listed in `refused_in_r.tsv`; `compare.py` relabels an `ERROR_R` row, nothing else changes. Not red, and in neither the PASS nor the FAIL count. If R starts fitting the row it reverts to its own status.", "", "| row | reason |", "|---|---|"]
for r in rows:
    if r["status"] == "REFUSED_IN_R": L.append(f"| `{r['row_id']}` | {r['notes'].split(' ; ')[0][len('REFUSED_IN_R: '):].replace('|', '/')} |")
L += ["", "## KNOWN_GAP rows", "", "Known, accepted gaps (Shinichi, 3 Dec 4:58 PM): not chased further, not red, not counted as FAIL. The row, its worst quantity and its numbers stay in the CSV. If a listed row stops failing it reverts to its own status.", "", "| row | quantity | max_rel_diff | reason |", "|---|---|---|---|"]
for r in rows:
    if r["status"] == "KNOWN_GAP": L.append(f"| `{r['row_id']}` | {r['quantity']} | {r['max_rel_diff']} | {r['notes'].split(' ; ')[0][len('KNOWN_GAP: '):].replace('|', '/')} |")
L += ["", "## How to re-run", "", "```", "cd docs/dev-log/parity-scorecard", "GLLVM_R_LIB=/path/to/Rlib JL_PROJECT=/path/to/GLLVModels.jl NPROC=40 ./run_scorecard.sh", "# optional: refresh candidate issue links", "python3 link_issues.py scorecard-<date>.csv linked.tsv && python3 compare.py rows.tsv work/out scorecard-<date>.csv linked.tsv", "```", "",
      "Requires R with gllvmTMB (+ ape), Julia with the GLLVModels.jl project instantiated, python3. `make_rows.py` wrote the first `rows.tsv`; rows and notes have since been added to `rows.tsv` by hand, so do not overwrite it. One process per row and language, 600 s cap (status TIMEOUT)."]
open(sys.argv[2], "w").write("\n".join(L) + "\n")
print("\n".join(L[:20]))
