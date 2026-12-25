#!/bin/bash
# run_one.sh <row_id> <lang: R|J> <datadir> <outdir>  -- one process per row/language, 600 s cap (status TIMEOUT)
ROW=$1; LANG_=$2; DATADIR=$3; OUTDIR=$4
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4
mkdir -p "$OUTDIR"
if [ "$LANG_" = "R" ]; then
  timeout 600 Rscript "$HERE/r_driver.R" "$ROW" "$DATADIR" "$OUTDIR" > "$OUTDIR/$ROW.R.log" 2>&1
else
  timeout 600 "${JULIA_BIN:-julia}" --project="${JL_PROJECT}" "$HERE/jl_driver.jl" "$ROW" "$DATADIR" "$OUTDIR" > "$OUTDIR/$ROW.J.log" 2>&1
fi
rc=$?
if [ $rc -eq 124 ]; then echo -e "#timeout\t600" > "$OUTDIR/$ROW.$LANG_.tsv"; fi
touch "$OUTDIR/$ROW.$LANG_.done"
