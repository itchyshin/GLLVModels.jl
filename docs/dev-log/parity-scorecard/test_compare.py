#!/usr/bin/env python3
"""test_compare.py : python3 test_compare.py -- checks the convergence, logLik and missing-SE rules of compare.py on small made-up rows (no R or Julia needed)."""
import csv, os, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
HEAD = "row_id\tfamily\tfeature\tkind\tr_call\tjulia_call\tnotes".split("\t")


def score(r_lines, j_lines, rid="demo", notes="", kind="fit", jcall="j"):
    """Run compare.py on one row and return its scorecard line."""
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "out"); os.mkdir(out)
        with open(os.path.join(d, "rows.tsv"), "w") as f:
            f.write("\t".join(HEAD) + "\n" + "\t".join([rid, "fam", "feat", kind, "r", jcall, notes]) + "\n")
        for side, lines in (("R", r_lines), ("J", j_lines)):
            with open(os.path.join(out, f"{rid}.{side}.tsv"), "w") as f:
                f.write("\n".join(["#rule\texact"] + lines) + "\n")
        card = os.path.join(d, "card.csv")
        subprocess.run([sys.executable, os.path.join(HERE, "compare.py"), os.path.join(d, "rows.tsv"), out, card],
                       check=True, capture_output=True)
        return next(csv.DictReader(open(card)))


class Convergence(unittest.TestCase):
    def test_both_converged_is_pass(self):
        r = score(["ll\t-10", "conv\t1"], ["ll\t-10.0", "conv\t1.0"])
        self.assertEqual(r["status"], "PASS"); self.assertNotIn("conver", r["notes"])

    def test_disagreement_is_fail_either_way(self):
        for a, b in (("1", "0.0"), ("0", "1.0")):
            r = score(["ll\t-10", f"conv\t{a}"], ["ll\t-10.0", f"conv\t{b}"])
            self.assertEqual(r["status"], "FAIL"); self.assertTrue(r["quantity"].startswith("conv("))
            self.assertIn("convergence flags disagree", r["notes"])

    def test_one_sided_flag_is_noted_not_failed(self):
        r = score(["ll\t-10"], ["ll\t-10.0", "conv\t0.0"])
        self.assertEqual(r["status"], "PASS"); self.assertIn("convergence not compared: only Julia reports a flag (0)", r["notes"])

    def test_neither_converged_is_noted(self):
        r = score(["ll\t-10", "conv\t0"], ["ll\t-10.0", "conv\t0.0"])
        self.assertEqual(r["status"], "PASS"); self.assertIn("neither side converged", r["notes"])

    def test_numeric_fail_keeps_its_quantity(self):
        r = score(["ll\t-10", "b.t1\t1", "conv\t1"], ["ll\t-10.0", "b.t1\t1.1", "conv\t0.0"])
        self.assertEqual(r["status"], "FAIL"); self.assertEqual(r["quantity"], "coef:b.t1")
        self.assertIn("convergence flags disagree", r["notes"])

    def test_behaviour_only_row_is_not_hidden(self):
        r = score(["n\t1", "conv\t1"], ["n\t1.0", "conv\t0.0"], notes="behaviour-only: runs")
        self.assertEqual(r["status"], "FAIL")

    def test_known_gap_row_still_shows_the_disagreement(self):
        r = score(["ll\t-10", "conv\t1"], ["ll\t-10.0", "conv\t0.0"], rid="fam_zi_nbinom2")
        self.assertEqual(r["status"], "FAIL")   # the listed reason is about phi, not about convergence


class RefusedInR(unittest.TestCase):
    def test_listed_row_is_relabelled(self):
        r = score(["#error\tnot implemented"], ["real_bootstrap\t1.0"], rid="ext_confint_bootstrap")
        self.assertEqual(r["status"], "REFUSED_IN_R"); self.assertTrue(r["notes"].startswith("REFUSED_IN_R: "))

    def test_other_rows_stay_error_r(self):
        self.assertEqual(score(["#error\tnot implemented"], ["b.t1\t1.0"])["status"], "ERROR_R")

    def test_listed_row_that_runs_keeps_its_status(self):
        self.assertEqual(score(["b.t1\t1"], ["b.t1\t1.0"], rid="fam_delta_beta")["status"], "PASS")


class ExportCheck(unittest.TestCase):
    def check(self, *labels):
        return score([], [f"#txt.jl.{n}\t{lab}" for n, lab in zip("ab", labels)], kind="export_check_jl", jcall="a / b")

    def test_all_exported_is_exists_only(self):
        self.assertEqual(self.check("exported", "exported")["status"], "EXISTS_ONLY")

    def test_partial_is_missing_and_names_the_gap(self):
        r = self.check("exported", "absent")
        self.assertEqual(r["status"], "MISSING_IN_JULIA"); self.assertIn("partial: b not exported", r["notes"])


class LogLik(unittest.TestCase):
    def test_every_loglik_key_uses_the_loglik_tolerance(self):
        for k in ("ll", "ind.ll", "lat.ll", "ll1", "ll.K2", "cmp.ll.1"):
            self.assertEqual(score([f"{k}\t-1645.63"], [f"{k}\t-1645.6300001"])["status"], "PASS")
            r = score([f"{k}\t-1645.63"], [f"{k}\t-1645.62"])
            self.assertEqual(r["status"], "FAIL", k); self.assertEqual(r["quantity"], "logLik:" + k)


class MissingSE(unittest.TestCase):
    def test_note_says_who_left_the_se_out(self):
        r = score(["ll\t-10", "se.b.t1\t1"], ["ll\t-10.0", "#txt.#txt.se_skip\tinvalid_curvature"])
        self.assertEqual(r["status"], "PASS"); self.assertIn("the driver asks and Julia refuses: invalid_curvature", r["notes"])
        self.assertNotIn("does not request", r["notes"]); self.assertIn("SE refused by Julia", r["quantity"])
        r = score(["ll\t-10", "se.b.t1\t1"], ["ll\t-10.0"])
        self.assertEqual(r["status"], "PASS"); self.assertIn("driver does not request SE", r["notes"])

    def test_an_se_missing_for_one_parameter_is_fail(self):
        both = ["ll\t-10", "b.t1\t1", "b.t2\t2", "se.b.t1\t1", "se.b.t2\t1"]
        self.assertEqual(score(both, both)["status"], "PASS")
        for r_lines, j_lines in ((both, both[:-1]), (both[:-1], both)):
            r = score(r_lines, j_lines)
            self.assertEqual(r["status"], "FAIL"); self.assertIn("se.b.t2", r["quantity"])


if __name__ == "__main__":
    unittest.main()
