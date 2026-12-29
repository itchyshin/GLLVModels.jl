"""Build or check the GLLVM interface inventory from installed R output."""
import argparse
import tempfile
import csv
import io
import re
import sys
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import parity_ledger as names

R = "217a2e6b3408e050da44018af4387ef4a8a3dc96"
J = "0425eade529ba63ace3b0c84670b230961e5eddf"
OUT = ROOT / "docs/design/r-julia-api"
KEY = ["r_name", "kind", "s3_class"]
FIELDS = KEY + ["r_args_and_defaults", "r_formals", "julia_keywords", "r_names_to_review", "targets", "return_columns", "scale_notes",
                "julia_name", "julia_exists", "julia_status", "stage", "disposition", "test_id"]
QUALIFIED = {"VP", "spde", "gr"}
NOTES = {
    "VP": "qualified name accepted; GllvmFit diagonal folding still needs review (#2127)",
    "gllvmTMB_wide": "private wrapper decision; closing run #1669",
    "confirmatory_lambda": "extra input forms in closing run #2112",
    "nbinom2": "fit type is not a family constructor",
    "tweedie": "fit type is not a family constructor",
    "ordinal_probit": "fit type alone does not select a link",
    "kernel_scalar": "verify common variance option",
    "kernel_unique": "verify unique variance option",
    "extract_Sigma_B": "present on main after #2113; candidate evidence in verified-cases.csv",
    "extract_Sigma_W": "present on main after #2113; candidate evidence in verified-cases.csv",
}
for pr, items in [(2080, "confint bootstrap_Sigma confint_inspect"),
                  (2081, "getLoadings getLV extract_loadings extract_lv_effects extract_correlations extract_proportions")]:
    for item in items.split():
        NOTES[item] = f"closing run #{pr}; exclude unmerged changes"


def render(fields, rows):
    out = io.StringIO()
    w = csv.DictWriter(out, fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def build(repo, source, signatures=None):
    ns = names.git_show(repo, R, "NAMESPACE")
    expected = {(n, "export", "") for n in names.r_exports(repo, R)}
    for generic, cls in re.findall(r"^S3method\(([^,]+),([^,)]+)\)$", ns, re.M):
        expected.add((generic.split("::")[-1].strip('"'), "S3", cls))
    rows = list(csv.DictReader(source))
    keys = [tuple(row[k] for k in KEY) for row in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("duplicate or missing interface keys: " + str(set(keys) ^ expected))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "src/GLLVModels.jl"
        path.parent.mkdir()
        path.write_text(names.git_show(ROOT, J, "src/GLLVModels.jl"))
        exports = names.julia_exports(Path(tmp))
    methods = defaultdict(list)
    for item in signatures or csv.DictReader((OUT / "signatures.csv").read_text().splitlines()):
        methods[item["name"]].append(item)
    for row in rows:
        n = row["r_name"]
        if not row["r_args_and_defaults"].startswith("function ("):
            raise ValueError(n)
        match = next((v for v in exports if names.norm(v) == names.norm(n)), "")
        if not match and names.ALIASES.get(n) in exports:
            match = names.ALIASES[n]
        if n in exports:
            match = n
        if not match and n == "df.residual" and "dof_residual" in exports:
            match = "dof_residual"
        status = ("exact export" if n == match else "different spelling" if match
                  else "no export match")
        if match and not methods[match]:
            status += "; no parsed method"
        keywords = sorted({kw for m in methods[match] for kw in m["keywords"].split("|") if kw})
        formal = [v for v in row["r_formals"].split("|") if v and v != "..."]
        row["julia_keywords"] = "|".join(keywords) or "(none parsed)"
        row["r_names_to_review"] = "|".join(v for v in formal if v not in keywords) or "(none)"
        target = row["s3_class"] or "public"
        if row["return_columns"] != "unmeasured":
            target = "gaussian_latent"
        scale = {"nbinom2": "check R phi versus Julia reciprocal",
                 "tweedie": "check nu versus p",
                 "extract_Sigma_B": "unit total", "extract_Sigma_W": "unit_obs total",
                 "extract_correlations": "check tier versus confidence level"}
        qualified = n in QUALIFIED and row["kind"] == "export"
        if qualified:
            if n in exports or not methods[n]:
                raise ValueError("qualified API changed: " + n)
            status = "qualified only (#1673, c77ff9057f); behavior still needs review"
            match = n
        row.update(targets=target, scale_notes=scale.get(n, "not assessed"),
                   julia_name=match or "unresolved",
                   julia_exists="qualified" if qualified else "export" if match else "unknown",
                   julia_status=status + ("; " + NOTES[n] if n in NOTES else ""),
                   stage="export visibility" if qualified else "interface review",
                   disposition="accepted difference" if qualified else "owed",
                   test_id="tools/r_oracle/test_ledger.py (visibility)" if qualified
                   else "tools/r_oracle/test_ledger.py (keys only)")
    return render(FIELDS, rows)


def outputs(repo, source):
    text = subprocess.check_output(["julia", "--startup-file=no", str(ROOT / "tools/r_oracle/signatures.jl"), J],
                                   cwd=ROOT, text=True)
    methods = [dict(zip(("name", "keywords", "source", "signature"), line.split("\t", 3)))
               for line in text.splitlines()]
    ledger = build(repo, source, methods)
    rows = list(csv.DictReader(io.StringIO(ledger)))
    used = {r["julia_name"] for r in rows}
    decisions = KEY + ["disposition", "julia_status", "test_id"]
    targets = sorted({r["targets"] for r in rows})
    return {"ledger.csv": ledger,
            "signatures.csv": render(["name", "keywords", "source", "signature"],
                                     [m for m in methods if m["name"] in used]),
            "dispositions.csv": render(decisions, [{k: r[k] for k in decisions} for r in rows]),
            "targets.csv": render(["target", "rows", "outputs_observed"],
                [dict(target=t, rows=sum(r["targets"] == t for r in rows),
                      outputs_observed=sum(r["targets"] == t and r["return_columns"]
                        not in ("unmeasured", "error on fixture") for r in rows)) for t in targets])}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("repo", type=Path)
    p.add_argument("source", type=argparse.FileType("r"))
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    for filename, result in outputs(args.repo, args.source).items():
        path = OUT / filename
        if args.write:
            path.write_text(result)
        elif path.read_text() != result:
            sys.exit("Interface drift in " + filename)
        print(filename, len(result.splitlines()) - 1, "rows")
