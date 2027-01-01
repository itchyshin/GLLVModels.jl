#!/bin/bash
# install_gllvmtmb.sh <gllvmTMB-checkout> <R-library-dir> : install gllvmTMB at the pinned commit and write
# build-provenance.dcf (GitSHA) into the installed package, which r_driver.R checks. Refuses any other commit.
PIN=77fe55fa5
SRC=${1:?gllvmTMB checkout}; LIB=${2:?target R library}
sha=$(git -C "$SRC" rev-parse HEAD) || exit 1
case "$sha" in $PIN*) ;; *) echo "checkout is at $sha, need $PIN (git -C $SRC checkout $PIN)"; exit 1;; esac
[ -z "$(git -C "$SRC" status --porcelain)" ] && dirty=FALSE || dirty=TRUE
mkdir -p "$LIB"; R CMD INSTALL --no-docs --no-test-load -l "$LIB" "$SRC" || exit 1
printf 'GitSHA: %s\nGitDirty: %s\nBuildTimeUTC: %s\n' "$sha" "$dirty" "$(date -u +%FT%TZ)" > "$LIB/gllvmTMB/build-provenance.dcf"
