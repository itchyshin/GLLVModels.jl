# Local GLLVM R and Julia parity closeout

## 1. Goal

Verify the pinned public inventory, execute the paired examples, and
render both documentation sites locally.

## 2. Implemented

The ordinary Julia fitting and post-fit workflows cover the scoped
pinned R calls. Both candidates use shared response names and unit keys.
The paired documentation shows both data layouts for the verified
examples. The final Julia manual lists the ridge verdict and retained
covariance comparison.

## 3a. Decisions and Rejected Alternatives

Keep the user-approved exceptions scoped to the affected operations.
Record the Julia package and direct core exit codes as returned by the
test tools. Identify baseline failures by assertion and evaluated value.

## 4. Files Touched

Julia code and tests were frozen at `f7c367e4053282516f7051262ccce8fe8d2e164f`.
The Julia manual is the documentation-only descendant
`f086620338d81e4e85b1e95095be0cbd2023c07e`. The R naming candidate is
`ca912665dfb587cc6fc7479702e7f6d3379ea38f`. The pinned R oracle is
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. The local inventory and
method-specific evidence are under `docs/design/r-julia-api/`.

## 5. Checks Run

The strict inventory check found 1,440 cases spanning all 284 keys.
The pinned R receipt matched 297 files and the installed shared library.
All seven paired tutorial, simulation, and figure stages returned zero.
R rendered 369 pages and matched 257 displayed code blocks across 14
articles. Julia rendered 39 pages and matched 758 blocks across 16 pages.
Both site navigation checks passed.

The first frozen Julia package run separated seven exact baseline
assertions from 25 new failed or errored assertions. Four focused replays
then passed 683 assertions on the repairs. On the corrected revision,
the four completed package shards recorded 337,511 passes, seven exact
main-baseline failures, and 100 broken cases in their main test summaries.
The direct core suite recorded 337,493 passes, the same seven baseline
failures, and 102 broken cases. Both raw suites returned exit one.
The separate README test passed six checks in each suite.

## 6. Tests of the Tests

Removing one R export or S3 registration makes the inventory check fail.
An altered line in an indented Julia example makes the rendered-code check
fail. The resume control verifies that the runner preserves completed
shards, rejects changed source inputs, and refuses to restart a live shard.

## 7a. Issue Ledger

There are 1,434 tested cases and six accepted differences. Four API keys
are covered solely by approved differences: JuliaCall startup, two
R-only private study printers, and qualified access to `spde` in Julia.
The case ledger records the local continuations from #2185, #2190,
#2065 and #2110 and the nested quadrature draft. The protected closing
run and the D-394 remote plotting hold remain in force.

## 8. Consistency Audit

The R candidate and pinned oracle resolve from separate libraries.
The Julia documentation-only revision has the same runtime, project
configuration, and tests as the corrected package freeze. The R and
Julia site receipts and guide outputs are in
`../gllvm-runtime/final-corrected-parity-1230/` relative to the active
checkout. The before and after source receipts matched. All 3,098
package and core input hashes agreed. Independent Rose review cleared
the scoped local inventory and recorded the baseline failures as a
release blocker.

## 9. What Did Not Go Smoothly

The first integrated package run found defects in the shared test
namespace, the historical Poisson error contract, post-fit help
signatures, and an interval test with an outdated expectation. The
corrected run also stopped its late-starting fourth shard at the shared
deadline. The runner preserved completed shards and retried the fourth
on the same revision.

## 10. Known Residuals

Both suites reproduce the seven current-main assertions in the Gamma
and Beta upper-boundary, GP1, and NB2 diagnostics tests. A release
still needs a clean package and core result. The two R-only study
printers and other approved differences are recorded in the ledger.

## 11. Team Learning

Check exported accessors in a shared test session with the dependency
present. Give delayed shards a timeout measured from their own launch.
Include Documenter-generated example blocks and indented fences in the
rendered-code comparison.

## 12. Cross-Product Coverage

| Covered here | `does NOT cover` |
| --- | --- |
| Pinned R inventory, agreed scope, paired tutorial workflows, and rendered sites | Release readiness, remote merges, and unrestricted cross-engine behavior |
