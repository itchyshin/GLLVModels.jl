# Handover: overnight parity / PR-cleanup session (2026-12-20)

From a cloud Claude Code session to a local session on the maintainer's machine.

## Done
- Fixed #2057 (`fit_gaussian_mi_phylo` raw `PosDefException` on an ill-conditioned phylo matrix).
  Commit on `claude/clever-volta-5j3pvp`: Acond clipped to PSD, indefinite line-search step returns `Inf`.
  Tests: `test_missing_predictor_phylo.jl` 9/9 existing + 4/4 new. Full suite NOT run. No PR opened.
- Closed duplicate PRs, each with a comment linking the kept one:
  - #2076 -> duplicate of #1651 (censored-Poisson `confint`)
  - #1627 -> duplicate of #1745 (`confint(fit)` one-arg UndefKeywordError)
  Both kept PRs (#1651, #1745) are `dirty` (merge conflicts) and need a rebase.

## Not done / for you
- ~396 other open PRs untouched. A two-lane duplicate scan found no other confident duplicates.
  Worth a human look: #1725 vs #2009 (both stabilise NB2 for large r in `twopart.jl`, different approaches).
- A broader "close as many as possible" pass was started (mechanical check of which PR branches are already
  contained in main) and not finished. Only close PRs that are merged-equivalent, superseded or duplicated; comment on each.
- #1952 (low-rank Bernoulli AGHQ speed) has no PR. #2057 is fixed on the branch but not merged.
- Could not find "mission control". Notion/Drive/repo searches found it only as a local board
  (`/p/gllvmTMB/julia-surface`, fed by a local vault). Its guidance was never read. Check it first.
- "Grokbot" and "Duet" could not be identified.

## Environment notes
- Cloud session needed Julia 1.10.10 from julialang-s3 (host was allowed via a new personal environment `gllvmodels-jl`).
- CLAUDE.md: no push without explicit instruction. Only the `claude/clever-volta-5j3pvp` branch was pushed; nothing went to `main`.
