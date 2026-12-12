#!/usr/bin/env python3
"""link_issues.py <scorecard.csv> <out linked.tsv> : keyword-match non-PASS rows to OPEN issues/PRs (read-only gh lists).
Needs gh logged in. Candidates only; review before relying on them."""
import sys, csv, json, subprocess, re
REPOS = {"GLLVModels.jl": "itchyshin/GLLVModels.jl", "gllvmTMB": "itchyshin/gllvmTMB"}
items = []
for short, repo in REPOS.items():
    for kind in ("issue", "pr"):
        out = subprocess.run(["gh", kind, "list", "-R", repo, "--state", "open", "--limit", "400", "--json", "number,title"], capture_output=True, text=True).stdout
        try:
            for x in json.loads(out): items.append((f"{short}#{x['number']}", x["title"].lower()))
        except Exception: pass
KW = [(r"^fam_nbinom2|^cov_nbinom2", ["nb2", "nbinom2", "negative binomial", "negbin"]), (r"nbinom1", ["nb1", "nbinom1"]), (r"gamma", ["gamma"]),
 (r"student", ["student"]), (r"tweedie", ["tweedie"]), (r"ordinal", ["ordinal"]), (r"betabin", ["beta-binomial", "betabin", "beta_binomial"]),
 (r"beta_logit|delta_beta", ["beta"]), (r"truncated", ["truncat"]), (r"censored", ["censor"]), (r"delta_", ["delta", "hurdle", "two-part"]),
 (r"^fam_zi", ["zero-inflat", "zip", "zinb", "zib", " zi "]), (r"phylo", ["phylo"]), (r"animal", ["animal", "pedigree"]), (r"kernel", ["kernel"]),
 (r"twolevel|dep_unit|indep_unit|latent_unique", ["two-level", "twolevel", "between", "within", "unique"]), (r"missing", ["missing", "mask", "na "]),
 (r"binomial|probit|cloglog", ["binomial", "probit", "cloglog"]), (r"gaussian", ["gaussian"]), (r"poisson", ["poisson"]), (r"lognormal", ["lognormal"]),
 (r"^cov_|weights|offset", ["covariate", "offset", "weight"]), (r"^miss_spatial", ["spatial", "spde"]), (r"^miss_plot", ["plot"]), (r"^miss_pedigree", ["pedigree"]),
 (r"^miss_|^ext_|^jonly", [])]
rows = list(csv.DictReader(open(sys.argv[1])))
w = open(sys.argv[2], "w")
for r in rows:
    if r["status"] == "PASS": continue
    toks = []
    for pat, t in KW:
        if re.search(pat, r["row_id"]): toks = t; break
    if r["row_id"].startswith("ext_") or not toks:
        words = [x for x in re.findall(r"[a-z_]{5,}", (r["feature"]).lower()) if x not in ("extract", "feature")][:3]
        toks = words
    hits = [n for n, t in items if any(k in t for k in toks)] if toks else []
    if r["status"] == "NOT_RUN": hits = hits[:3]
    w.write(f"{r['row_id']}\t{';'.join(hits[:3])}\n")
w.close()
