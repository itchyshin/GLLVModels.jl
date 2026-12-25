"""Controls for tools/core070_grouping_p1_receipts.py (issue #824). Pure Python and git; no R, no Julia.

1. The tracked receipts pass --check: the run commit is an ancestor of HEAD and the runners are unchanged since.
2. The batch verifier accepts R results from the library of a tracked P1 oracle build only. A result that names
   another library, an unknown build.json, or another gllvmTMB version is refused.
3. The fixture check binds the committed CSV bytes to the manifest, and lets the generator differ from them only by
   the last-digit rounding of the platform's log and cos.

Usage: python3 tools/test_core070_grouping_p1_receipts.py
"""
import contextlib
import copy
import io
from pathlib import Path
import sys
import tomllib
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core070_grouping_p1_fixtures as fixtures  # noqa: E402
import core070_grouping_p1_receipts as mod  # noqa: E402

RUN = mod.ROOT / mod.RUN_REL


class GroupingReceipts(unittest.TestCase):
    def setUp(self):
        self.r = mod.load(RUN / "r-results.json")
        self.j = tomllib.loads((RUN / "julia-results.toml").read_text())
        self.manifest = mod.load(mod.ROOT / mod.FIX_REL / "manifest.json")

    def status(self, **changes):
        r = copy.deepcopy(self.r)
        r.update(changes)
        return mod.verify(r, self.j, self.manifest)[0]

    def test_tracked_receipts_are_current(self):
        with contextlib.redirect_stdout(io.StringIO()):
            mod.check()

    def test_every_tracked_oracle_build_is_accepted_from_its_own_library_only(self):
        builds = mod.oracle_builds()
        self.assertGreaterEqual(len(builds), 4)
        for digest, library in builds.items():
            with self.subTest(library=library):
                self.assertEqual(self.status(oracle_build_json_sha256=digest, loaded_path=f"{library}/gllvmTMB"), "PASS")
                self.assertEqual(self.status(oracle_build_json_sha256=digest, loaded_path="/other/library/gllvmTMB"), "FAIL")

    def test_unknown_build_and_other_version_are_refused(self):
        self.assertEqual(self.status(oracle_build_json_sha256="0" * 64), "FAIL")
        self.assertEqual(self.status(gllvmTMB_version="0.8.0"), "FAIL")

    def test_fixture_check(self):
        committed = {lvl: (fixtures.OUT / f"{lvl}.csv").read_bytes() for lvl in fixtures.SEEDS}

        def shifted(by):
            head, first, *rest = committed["unit"].decode().splitlines()
            *labels, value = first.split(",")
            return {**committed, "unit": ("\n".join([head, ",".join([*labels, repr(float(value) + by)]), *rest]) + "\n").encode()}

        self.assertNotEqual(shifted(2.0 ** -52)["unit"], committed["unit"])
        self.assertEqual(fixtures.drift(self.manifest, committed, shifted(2.0 ** -52)), [])  # rounding of the platform
        self.assertEqual(fixtures.drift(self.manifest, committed, shifted(1e-12)), ["unit.csv"])  # another generator
        self.assertEqual(fixtures.drift(self.manifest, shifted(2.0 ** -52), committed), ["unit.csv"])  # edited data
        other_model = {**self.manifest, "model": {**self.manifest["model"], "sigma_eps": 0.5}}
        self.assertEqual(fixtures.drift(other_model, committed, committed), ["manifest.json"])


if __name__ == "__main__":
    unittest.main()
