#!/bin/bash
# run_rows5.sh <workdir> <scorecard.csv> -- fixtures, both languages, comparison for rows5.tsv.
#   env: R_LIBS (library with gllvmTMB), GLLVMTMB_SHA (default 72c6844db; checked), JL_PROJECT (default this checkout), JULIA_BIN, JULIA_ARGS,
#        COMPARE_PY: another compare.py (default the one next to this file).
# run_scorecard.sh runs these rows too; this script is for running them alone, for example with JULIA_ARGS=--check-bounds=yes.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; W=$1; OUT=$2; mkdir -p "$W/data" "$W/out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS="${JULIA_NUM_THREADS:-4}"
Rscript -e 's <- read.dcf(file.path(find.package("gllvmTMB"), "build-provenance.dcf"), fields = "GitSHA")[1, 1]; cat(s, R.version.string, "\n"); quit(status = !startsWith(s, commandArgs(TRUE)))' "${GLLVMTMB_SHA:-72c6844db}" || exit 1
Rscript "$HERE/rows5_data.R" "$W/data" || exit 1
for i in $(awk -F'\t' 'NR>1 && $4=="fit"{print $1}' "$HERE/rows5.tsv"); do
  timeout 600 Rscript "$HERE/rows5_r.R" "$i" "$W/data" "$W/out" > "$W/out/$i.R.log" 2>&1
  timeout 600 "${JULIA_BIN:-julia}" ${JULIA_ARGS:-} --project="${JL_PROJECT:-$HERE/../../..}" "$HERE/rows5_jl.jl" "$i" "$W/data" "$W/out" > "$W/out/$i.J.log" 2>&1
done
python3 "${COMPARE_PY:-$HERE/compare.py}" "$HERE/rows5.tsv" "$W/out" "$OUT"
