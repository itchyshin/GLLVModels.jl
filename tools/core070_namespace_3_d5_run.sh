#!/bin/bash
# Launcher for the namespace-3 (D5) batch: one R fit, then one Julia run, sequential, single threads.
#
# usage: GLLVMTMB_ORACLE_LIB=<frozen P1 library> RUN_COMMIT=<40-hex commit of the exported tree> \
#        bash tools/core070_namespace_3_d5_run.sh <tree> <julia-env> <outdir>
#   <tree>       the GLLVModels tree the Julia half runs on (a `git archive` export of RUN_COMMIT is fine)
#   <julia-env>  a Julia project that has <tree> developed (Pkg.develop(path = <tree>))
#   <outdir>     created here; must not already hold results (one run, no reseeding)
# Writes run-commit.json: {"glvmodels_commit": RUN_COMMIT, "dirty": <git status of <tree>>, ...} next to the results.
# A git-archive export has no .git, so "dirty" is [] there and the tree is bound by the source_sha256 that the
# Julia half writes into julia-results.json (the receipt tool compares it with the run commit's tree).
# Applies no bar; tools/core070_namespace_3_p1_receipts.py reads the directory.
set -euo pipefail
[ $# -eq 3 ] || { echo "usage: see header" >&2; exit 2; }
TREE=$1; ENVDIR=$2; OUT=$3
[[ "${RUN_COMMIT:-}" =~ ^[0-9a-f]{40}$ ]] || { echo "RUN_COMMIT must be a 40-hex commit" >&2; exit 2; }
[ -n "${GLLVMTMB_ORACLE_LIB:-}" ] || { echo "GLLVMTMB_ORACLE_LIB must be set" >&2; exit 2; }
[ ! -e "$OUT/julia-results.json" ] || { echo "$OUT already holds results; one run only" >&2; exit 2; }
mkdir -p "$OUT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1
Rscript "$TREE/tools/core070_namespace_3_d5_batch.R" "$OUT"
julia --project="$ENVDIR" "$TREE/tools/core070_namespace_3_d5_batch.jl" "$OUT"
if [ -e "$TREE/.git" ]; then
  [ "$(git -C "$TREE" rev-parse HEAD)" = "$RUN_COMMIT" ] || { echo "$TREE is not at RUN_COMMIT" >&2; exit 2; }
  DIRTY=$(git -C "$TREE" status --porcelain | sed 's/\\/\\\\/g; s/"/\\"/g; s/^/"/; s/$/"/' | paste -sd, -)
else
  DIRTY=""
fi
printf '{"glvmodels_commit": "%s", "dirty": [%s], "tree_export": "git archive of the commit, no .git directory", "threads": {"julia": 1, "openblas": 1, "omp": 1}}\n' \
  "$RUN_COMMIT" "$DIRTY" > "$OUT/run-commit.json"
echo RUN-COMPLETE
