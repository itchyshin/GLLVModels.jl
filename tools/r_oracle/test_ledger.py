"""Run with python3 -B tools/r_oracle/test_ledger.py /path/to/gllvmTMB."""
import csv
import sys

from pathlib import Path

from ledger import OUT, ROOT, build

repo = Path(sys.argv[1])
path = OUT / "ledger.csv"
with path.open() as source:
    if build(repo, source) != path.read_text():
        raise AssertionError("committed inventory is stale")
with path.open() as source:
    rows = list(csv.DictReader(source))
for kind in ("export", "S3"):
    index = next(i for i, row in enumerate(rows) if row["kind"] == kind)
    lines = path.read_text().splitlines(keepends=True)
    del lines[index + 1]
    try:
        build(repo, lines)
    except ValueError as exc:
        if "missing interface keys" not in str(exc):
            raise
    else:
        raise AssertionError(f"undetected missing {kind}")
print("Pinned keys match. Removing an export or S3 method fails as expected.")

accepted = {r["r_name"] for r in rows if r["disposition"] == "accepted difference"}
if accepted != {"gr", "spde", "VP"}:
    raise AssertionError("qualified-only exceptions differ from #1673")

with (OUT / "verified-cases.csv").open() as source:
    cases = list(csv.DictReader(source))
keys = {(r["r_name"], r["kind"], r["s3_class"]) for r in rows}
seen = set()
evidenced_keys = set()
for case in cases:
    key = (case["r_name"], case["kind"], case["s3_class"])
    if key not in keys or case["case"] in seen or not case["scope"]:
        raise AssertionError(f"invalid or repeated verified case: {case}")
    seen.add(case["case"])
    evidenced_keys.add(key)
    if case["status"] not in {"tested", "accepted difference"}:
        raise AssertionError(f"invalid verified status: {case['case']}")
    if case["status"] == "accepted difference" and not case["decision"]:
        raise AssertionError(f"missing decision for a verified difference: {case['case']}")
    for check in case["checks"].split("|"):
        if not (ROOT / check).is_file():
            raise AssertionError(f"missing check for {case['case']}: {check}")
print(f"{len(cases)} verified cases name inventory keys and existing checks.")
print(f"{len(evidenced_keys)} of {len(keys)} pinned keys have scoped cases, leaving {len(keys - evidenced_keys)} without a scoped case.")
