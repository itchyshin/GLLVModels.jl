#!/bin/bash
# run_scorecard.sh -- ONE command: simulate data (fixed seeds), run every "fit" row in R and Julia in parallel,
# compare, write scorecard-<date>.csv.  Run from docs/dev-log/parity-scorecard/ (paths relative to this file).
#   env: GLLVM_R_LIB (R library holding gllvmTMB; default $HOME/R/lib), JL_PROJECT (GLLVModels.jl checkout; default ../..),
#        JULIA_BIN (default julia), NPROC (default 40), SCORE_DATE (default today), WORKDIR (default ./work)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export R_LIBS="${GLLVM_R_LIB:-$HOME/R/lib}${R_LIBS:+:$R_LIBS}"
export JL_PROJECT="${JL_PROJECT:-$HERE/../../..}"; export JULIA_BIN="${JULIA_BIN:-julia}"
NPROC="${NPROC:-40}"; DATE="${SCORE_DATE:-$(date +%F)}"; WORK="${WORKDIR:-$HERE/work}"
"$JULIA_BIN" --project="$JL_PROJECT" -e 'using GLLVModels' || { echo 'Julia project not ready: run julia --project=$JL_PROJECT -e "using Pkg; Pkg.instantiate()" first'; exit 1; }
mkdir -p "$WORK/out" "$WORK/data"; rm -f "$WORK"/out/*.done
( cd "$HERE" && Rscript sim_data.R "$WORK/data" ) || exit 1
ids=$(awk -F'\t' 'NR>1 && $4=="fit"{print $1}' "$HERE/rows.tsv")
for l in R J; do for i in $ids; do echo "$i $l"; done; done | xargs -P "$NPROC" -L1 bash -c "\"$HERE/run_one.sh\" \$0 \$1 \"$WORK/data\" \"$WORK/out\""
python3 "$HERE/compare.py" "$HERE/rows.tsv" "$WORK/out" "$HERE/scorecard-$DATE.csv" "$HERE/linked.tsv"
echo "DONE $(date)" > "$WORK/DONE"
