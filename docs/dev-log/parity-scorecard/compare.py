#!/usr/bin/env python3
"""compare.py <rows.tsv> <outdir> <scorecard.csv> [linked.tsv] -- compare R vs Julia per-row TSVs.
Tolerance: |a-b| <= 1e-6 + 1e-4*max(|a|,|b|) for coefficients, SEs, covariance entries, dispersions;
logLik: 1e-6 + 1e-6*max(|a|,|b|) and ONLY when both sides report the same integration rule.
3 Dec PM decisions (scorecard only, approved by Shinichi): (1) non-logLik quantities with max(|a|,|b|) < 0.05 get an absolute
floor of 1e-4 (so a near-zero entry is not failed on relative noise); (2) d.df.* quantities above ~1e3 on either side are
SKIPPED (flat likelihood at the Gaussian limit: df is not identified), recorded in the row notes; not a package skip."""
import sys, os, csv, math, re
rows_f, outdir, out_csv = sys.argv[1:4]
linked = {}
if len(sys.argv) > 4 and os.path.exists(sys.argv[4]):
    for l in open(sys.argv[4]):
        p = l.rstrip("\n").split("\t")
        if len(p) >= 2: linked[p[0]] = p[1]
# Rows whose Julia error is a verified wrong-call-shape defect that is not a MethodError (here: needs a confirmatory fit).
HARNESS_CALL_SHAPE = {"ext_flag_unreliable_loadings"}
COLS = "pair,row_id,family,feature,r_call,julia_call,status,quantity,max_rel_diff,r_loglik,julia_loglik,rule,linked,notes".split(",")

def load(path):
    d, meta = {}, {}
    if not os.path.exists(path): return None, None
    for l in open(path):
        l = l.rstrip("\n")
        if not l: continue
        p = l.split("\t", 1)
        if len(p) < 2: continue
        k, v = p
        if k.startswith("#"): meta[k[1:]] = v
        else:
            try: d[k] = float(v)
            except ValueError: meta["txt." + k] = v
    return d, meta

def grp(k):
    if is_ll(k): return "logLik"
    if k.startswith("se."): return "se"
    if k.startswith("b."): return "coef"
    if k.startswith("g."): return "coef"
    if k.startswith("S."): return "Sigma"
    if k.startswith("d."): return "dispersion"
    return "other"

def is_ll(k):
    """True for every log-likelihood key: "ll", and the per-fit keys of rows with several fits ("ind.ll", "ll1", "ll.K2", "cmp.ll.1")."""
    return re.fullmatch(r"(?:[A-Za-z]+\.)*ll(?:\.?K?\d+)?", k) is not None

ABS_FLOOR, ABS_FLOOR_BELOW, DF_SKIP = 1e-4, 0.05, 1e3  # 3 Dec PM decisions 1 and 2 (scorecard only)

def cmp_row(r, j, rrule, jrule):
    worst = (-1.0, "", 0.0); n = 0; det = []; skipped_ll = False; skipped_df = []
    for k in sorted(set(r) & set(j)):
        if k == "conv" or k.startswith("x."): continue
        a, b = r[k], j[k]
        if math.isnan(a) and math.isnan(b): continue
        if is_ll(k) and (rrule != jrule): skipped_ll = True; continue
        diff = abs(a - b) if not (math.isnan(a) or math.isnan(b)) else float("inf")
        scale = max(abs(a), abs(b))
        if k.startswith("d.df") and scale > DF_SKIP:
            skipped_df.append(k); continue
        ar, br = 1e-6, (1e-6 if is_ll(k) else 1e-4)
        if not is_ll(k) and scale < ABS_FLOOR_BELOW: ar = ABS_FLOOR
        ratio = diff / (ar + br * scale)
        rel = diff / max(scale, 1e-6)
        n += 1; det.append((k, a, b, rel, ratio <= 1))
        if ratio > worst[0]: worst = (ratio, grp(k) + ":" + k, rel)
    return worst, n, det, skipped_ll, skipped_df

def conv_check(r, j):
    """Compare the converged flags (key "conv", 1 or 0). Returns (disagree, note); a flag only one side reports is noted, not failed."""
    a, b = r.get("conv"), j.get("conv")
    if a is None and b is None: return False, ""
    if a is None: return False, f"convergence not compared: only Julia reports a flag ({b:g})"
    if b is None: return False, f"convergence not compared: only R reports a flag ({a:g})"
    if a != b: return True, f"convergence flags disagree: R={a:g}, Julia={b:g}"
    return False, "neither side converged" if a == 0 else ""

out = []; detail = []
# KNOWN_GAP (Shinichi, 3 Dec 4:58 PM): rows listed in known_gaps.tsv that come out FAIL are relabelled KNOWN_GAP,
# with the one-line reason prefixed to the notes. Scorecard label only: no tolerance, driver or package change.
# A listed row that is not FAIL keeps its own status (so a gap that closes shows up as PASS, not as a stale label).
def load_known_gaps():
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "known_gaps.tsv")
    if not os.path.exists(f): return {}
    return {l.split("\t")[0]: l.rstrip("\n").split("\t", 1)[1] for l in list(open(f))[1:] if "\t" in l}
KNOWN_GAPS = load_known_gaps()
def apply_known_gap(rec, conv_dis=False):
    # the listed reasons are about numbers, so a row whose convergence flags disagree stays FAIL
    if rec["status"] == "FAIL" and rec["row_id"] in KNOWN_GAPS and not conv_dis:
        rec["status"] = "KNOWN_GAP"; rec["notes"] = "KNOWN_GAP: " + KNOWN_GAPS[rec["row_id"]] + (" ; " + rec["notes"] if rec["notes"] else "")
    return rec
# REFUSED_IN_R (Shinichi, 17 Dec 2026 6:49 AM MT): rows listed in refused_in_r.tsv that come out ERROR_R are relabelled
# REFUSED_IN_R (R refuses the model by design and no valid R comparator exists), with the reason prefixed to the notes.
# Same rules as KNOWN_GAP: scorecard label only, and a listed row that is not ERROR_R keeps its own status.
def load_refused_in_r():
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "refused_in_r.tsv")
    if not os.path.exists(f): return {}
    return {l.split("\t")[0]: l.rstrip("\n").split("\t", 1)[1] for l in list(open(f))[1:] if "\t" in l}
REFUSED_IN_R = load_refused_in_r()
def apply_refused_in_r(rec):
    if rec["status"] == "ERROR_R" and rec["row_id"] in REFUSED_IN_R:
        rec["status"] = "REFUSED_IN_R"; rec["notes"] = "REFUSED_IN_R: " + REFUSED_IN_R[rec["row_id"]] + (" ; " + rec["notes"] if rec["notes"] else "")
    return rec

for row in csv.DictReader(open(rows_f), delimiter="\t"):
    rid = row["row_id"]; kind = row["kind"]
    rec = {c: "" for c in COLS}
    rec.update(pair="gllvm", row_id=rid, family=row["family"], feature=row["feature"], r_call=row["r_call"], julia_call=row["julia_call"], notes=row["notes"], linked=linked.get(rid, ""))
    r, rm = load(os.path.join(outdir, rid + ".R.tsv")); j, jm = load(os.path.join(outdir, rid + ".J.tsv"))
    notes = [row["notes"]] if row["notes"] else []; conv_dis = False
    def err(m): return m.get("error", "") if m else ""
    def tmo(m): return m is not None and "timeout" in m
    if kind == "not_run":
        rec["status"] = "NOT_RUN"; rec["notes"] = row["notes"]; out.append(rec); continue
    if kind == "export_check_jl":
        # Antigravity 16 Dec (refs #1649): Julia export check written by export_check.jl (jl.<name>: 1 exported,
        # 0.5 defined but not exported, 0 absent). Scored from the check only, never PASS:
        #   every listed name exported              -> EXISTS_ONLY (feature present; no value compared)
        #   some listed names exported/defined      -> MISSING_IN_JULIA, note says partial and names what is missing
        #   no listed name present, or check failed -> MISSING_IN_JULIA
        names_ = [x.strip() for x in row["julia_call"].split("/") if x.strip()]
        if j is None or err(jm):
            rec["status"] = "MISSING_IN_JULIA"; notes.append("export check did not run" + (": " + err(jm)[:120] if err(jm) else ""))
        else:
            lab = {n: jm.get("txt.jl." + n, "absent") for n in names_}
            full = [n for n in names_ if lab[n] == "exported"]
            unexp = [n for n in names_ if lab[n] == "defined_not_exported"]
            absent = [n for n in names_ if lab[n] == "absent"]
            parts = ["export check: " + ", ".join(f"{n} {lab[n].replace('_', ' ')}" for n in names_)]
            if len(full) == len(names_) and names_:
                rec["status"] = "EXISTS_ONLY"; rec["quantity"] = "export check"; parts.append("all listed names exported; no values compared")
            else:
                rec["status"] = "MISSING_IN_JULIA"
                if full or unexp:
                    parts.append("partial: " + ", ".join(unexp + absent) + " not exported from GLLVModels")
            notes.extend(parts)
        rec["notes"] = "; ".join(n for n in notes if n); out.append(rec); continue
    if kind == "static_missing_jl" or kind == "static_missing_r":
        rec["status"] = "MISSING_IN_JULIA" if kind == "static_missing_jl" else "MISSING_IN_R"
        if kind == "static_missing_jl" and r is not None:
            if err(rm): notes.append("R side call also failed: " + err(rm)[:120])
            else: notes.append("R call ran OK (" + str(len(r)) + " numeric outputs)")
        if kind == "static_missing_r" and j is not None:
            if err(jm): notes.append("Julia call failed: " + err(jm)[:120])
            else: notes.append("Julia call ran OK")
        rec["notes"] = "; ".join(notes); out.append(rec); continue
    if r is None and j is None:
        rec["status"] = "NOT_RUN"; rec["notes"] = "; ".join(notes + ["no output files"]); out.append(rec); continue
    if tmo(rm) or tmo(jm):
        rec["status"] = "TIMEOUT"; notes.append("timeout(600s): " + ("R " if tmo(rm) else "") + ("Julia" if tmo(jm) else ""))
        rec["notes"] = "; ".join(notes); out.append(rec); continue
    re_, je_ = err(rm), err(jm)
    if r is None: rec["status"] = "NOT_RUN"; notes.append("R output missing"); rec["notes"] = "; ".join(notes); out.append(rec); continue
    if j is None: rec["status"] = "NOT_RUN"; notes.append("Julia output missing"); rec["notes"] = "; ".join(notes); out.append(rec); continue
    if (je_ and je_.startswith("not attempted")) or (re_ and re_.startswith("not attempted")):
        rec["status"] = "NOT_RUN"; notes.append("driver for one side not written within job window; " + (("R: " + re_[:100]) if re_ else "R ran") + "; " + ("Julia: " + je_[:60] if je_ else "Julia ran"))
    elif je_ and "NO_JULIA_ROW_DEFINED" in je_:
        # same precedence as DRModels.jl #1689: no code on one side is MISSING_IN_<side>, even if the other side also refused
        rec["status"] = "MISSING_IN_JULIA"; notes.append("no Julia equivalent found" + ("; R call also failed: " + re_[:110] if re_ else ""))
    elif re_ and "NO_R_ROW_DEFINED" in re_:
        rec["status"] = "MISSING_IN_R"; notes.append("no R equivalent found" + ("; Julia call also failed: " + je_[:110] if je_ else ""))
    elif re_ and je_:
        rec["status"] = "REFUSED_BOTH"; notes.append("R: " + re_[:110] + " | Julia: " + je_[:110])
    elif re_:
        rec["status"] = "ERROR_R"; notes.append(re_[:200])
    elif je_ and (re.search(r"MethodError|UndefVarError", je_) or rid in HARNESS_CALL_SHAPE):
        # Same rule as DRModels.jl #1689: a MethodError/UndefVarError (or a hand-audited wrong-fit-type call) is a
        # call-shape defect in this scorecard's driver, not a stated Julia refusal and not a Julia bug.
        rec["status"] = "HARNESS_ERROR"
        notes = [n for n in notes if not n.startswith("behaviour-only")]
        notes.append("Julia call raised an error from a wrong call shape in the driver (triage the call; not a stated refusal): " + je_[:200])
    elif je_:
        rec["status"] = "ERROR_JULIA"; notes.append(je_[:200])
    else:
        rrule, jrule = rm.get("rule", ""), jm.get("rule", "")
        rec["rule"] = rrule if rrule == jrule else f"R:{rrule}/Julia:{jrule}"
        rec["r_loglik"] = r.get("ll", ""); rec["julia_loglik"] = j.get("ll", "")
        worst, n, det, skipped_ll, skipped_df = cmp_row(r, j, rrule, jrule)
        if skipped_ll: notes.append("logLik not compared: integration rules differ")
        if skipped_df: notes.append("documented skip (3 Dec PM decision): " + ",".join(skipped_df) + " above 1e3 not compared (flat likelihood at the Gaussian limit; scorecard skip, not a package skip)")
        for k, a, b, rel, ok in det: detail.append((rid, k, a, b, rel, ok))
        # one-sided SE availability is a gap
        rse = {k for k in r if k.startswith("se.")}; jse = {k for k in j if k.startswith("se.")}
        miss = []
        if rse and not jse: miss.append("Julia SE unavailable" + (" (" + jm.get("note", "")[:80] + ")" if "note" in jm else ""))
        if jse and not rse: miss.append("R SE unavailable")
        part = sorted(rse ^ jse) if rse and jse else []   # both sides report SEs, but not for the same parameters
        extra = sorted((set(r) ^ set(j)) - {k for k in set(r) ^ set(j) if k.startswith("se.") or k.startswith("#")})
        extra = [k for k in extra if k != "conv" and not k.startswith("x.")]
        # one-sided non-SE keys: a coefficient/dispersion/covariance entry that only one side reports is a FAIL
        # (same as DRModels.jl #1689 "coefset"); it is not silently dropped
        ur_ = [k for k in extra if k in r]; uj_ = [k for k in extra if k in j]
        if n == 0: rec["status"] = "NOT_RUN"; notes.append("no comparable quantities")
        elif worst[0] > 1:
            rec["status"] = "FAIL"; rec["quantity"] = worst[1]; rec["max_rel_diff"] = f"{worst[2]:.3g}"
        elif extra:
            rec["status"] = "FAIL"; rec["quantity"] = f"keyset(R-only={ur_[:4]};J-only={uj_[:4]})"
            if worst[0] > 0: rec["max_rel_diff"] = f"{worst[2]:.3g}"
        elif part:
            rec["status"] = "FAIL"; rec["quantity"] = f"se_missing(R-only={[k for k in part if k in r][:4]};J-only={[k for k in part if k in j][:4]})"
        elif miss and ("SE_FAILED" in jm.get("note", "") or "R SE unavailable" in miss):
            rec["status"] = "FAIL"; rec["quantity"] = "se_missing"; notes.extend(miss)
        elif miss:
            rec["status"] = "PASS"; rec["max_rel_diff"] = f"{max(d[3] for d in det):.3g}"; refused = next((v for k, v in jm.items() if k.endswith("txt.se_skip")), "")   # jl_driver.jl writes "#txt.#txt.se_skip"
            rec["quantity"] = f"{n} quantities (SE {'refused by Julia' if refused else 'not computed by driver'})"
            notes.append("Julia SE not compared (" + ("the driver asks and Julia refuses: " + refused[:100] if refused else "driver does not request SE for this fitter") + ")")
        else:
            rec["status"] = "PASS"; rec["quantity"] = f"{n} quantities"; rec["max_rel_diff"] = f"{max(d[3] for d in det):.3g}"
        # README: disagreeing converged flags are a FAIL. A row that already failed on a number keeps that quantity.
        conv_dis, conv_note = conv_check(r, j)
        if conv_note: notes.append(conv_note)
        if conv_dis and rec["status"] == "PASS":
            rec["status"] = "FAIL"; rec["quantity"] = f"conv(R={r['conv']:g};Julia={j['conv']:g})"
        if rm.get("note"): notes.append("R note: " + rm["note"][:100])
        if jm.get("note") and "SE_FAILED" not in jm["note"]: notes.append("Julia note: " + jm["note"][:100])
    if rec["status"] == "PASS" and row["notes"].startswith("behaviour-only"):
        # Same definition as DRModels.jl #1689: the row only checks that the feature runs; no value is compared.
        rec["status"] = "EXISTS_ONLY"; rec["quantity"] = "exists"; rec["max_rel_diff"] = ""
    rec["notes"] = "; ".join(n for n in notes if n)
    apply_known_gap(rec, conv_dis)
    apply_refused_in_r(rec)
    out.append(rec)
with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(out)
with open(os.path.splitext(out_csv)[0] + "-details.tsv", "w") as f:
    f.write("row_id\tkey\tr\tjulia\trel_diff\twithin_tol\n")
    for d in detail: f.write("\t".join(str(x) for x in d) + "\n")
from collections import Counter
c = Counter(r["status"] for r in out)
print(dict(c), "PASS%=", round(100 * c["PASS"] / max(1, len(out)), 1))
