#!/bin/bash
# finalize.sh <scorecard-date> : (Mac) pull Totoro results, recompare with links, write SUMMARY.md
D=${1:-2026-12-03}; HERE="$(cd "$(dirname "$0")" && pwd)"; W=$HERE/../work/res; mkdir -p $W
ssh totoro 'cd ~/parity-scorecard-1202/e2e/GLLVModels.jl/docs/dev-log/parity-scorecard; tar cf - work/out' | tar xf - -C $W
python3 $HERE/compare.py $HERE/rows.tsv $W/work/out $W/sc_raw.csv >/dev/null
python3 $HERE/link_issues.py $W/sc_raw.csv $HERE/linked.tsv
python3 $HERE/compare.py $HERE/rows.tsv $W/work/out $HERE/scorecard-$D.csv $HERE/linked.tsv
python3 $HERE/summarize.py $HERE/scorecard-$D.csv $HERE/SUMMARY.md >/dev/null
