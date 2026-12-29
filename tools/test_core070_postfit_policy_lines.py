"""The P1 postfit-policy contract cites the R code at its P1 line numbers (issue #830). Pure Python, no R, no clone.

Each r_call of the P1 contract must be the P0 r_call with the line numbers of core070_postfit_p1_contract.P1_LINES.
The generator checks that table against the R source at both commits. CORE070-POSTFIT-COEF-EMPTY-NATIVE is left out:
its P1 text was rewritten under its own approval and cites no line.

Usage: python3 tools/test_core070_postfit_policy_lines.py
"""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core070_postfit_p1_contract as mod  # noqa: E402


class PolicyLines(unittest.TestCase):
    def test_every_citation_is_at_p1_lines(self):
        p0, p1 = (json.loads((d / f"postfit-policy-batch-contract{s}.json").read_text())["cases"]
                  for d, s in ((mod.P0_DIR, ""), (mod.OUT_DIR, "-p1")))
        self.assertEqual([c["case_id"] for c in p0], [c["case_id"] for c in p1])
        for a, b in zip(p0, p1):
            if a["case_id"] != "CORE070-POSTFIT-COEF-EMPTY-NATIVE":
                with self.subTest(case=a["case_id"]):
                    self.assertEqual(b["r_call"], mod.lines_at_p1(a["r_call"]))
        nobs = next(c for c in p1 if c["case_id"] == "CORE070-POSTFIT-NOBS-COUNT-NATIVE")
        self.assertIn("R/methods-gllvmTMB.R:1216-1231", nobs["r_call"])


if __name__ == "__main__":
    unittest.main()
