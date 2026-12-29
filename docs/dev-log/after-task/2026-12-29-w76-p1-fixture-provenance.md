# Wave 76 P1 fixture provenance

## 1. Goal

Advance #1652 by finding P1 R fixture runners outside the original naming convention and checking that the coefficient diagnostic actually uses the pinned R build.

## 2. Implemented

The inventory checks both fixture roots and all of `tools/` for P1 runners that load gllvmTMB. It uses the filename, pin declaration, commit, and version clues. The coefficient diagnostic verifies the build marker for the loaded package before fitting. The shared fixture guard checks the loaded namespace's path and version against the installation that owns the commit marker.

## 3a. Decisions and Rejected Alternatives

I selected one issue because the numerical fit and inference candidates reviewed either had active PRs or reached files on the Wave 76 exclusion list. I used the existing build-marker check for the coefficient diagnostic, and kept the narrower #825 assertions for scripts tied to historical receipts.

## 4. Files Touched

- `tools/p1_fixture_discovery.jl` and `tools/core070_coef_empty_pair_draft.R`
- `test/fixtures/p1_gllvmtmb_guard.R`
- `test/auto/test_p1_gllvmtmb_guard_825.jl` and `test/auto/test_w76_p1_fixture_provenance.jl`
- `news/w76-p1-fixture-provenance.md`, this report, and the Wave 76 check-log entry under `docs/dev-log/check-log.d`
- The five-line PR summary was written outside the repository under `/tmp/codex-w76/logs`

## 5. Checks Run

Julia 1.13.5 passed 66 Wave 76 checks, 301 existing #825 checks, 2,888 test-file assignment checks, and 3,997 news fragment checks. The Wave 76 inventory found 56 runners. Core shard 25/64 stopped at 81 passes, one NB2 likelihood assertion failure, and a missing `JSON3` dependency in an existing test file.

Sourcing `R/chibar.R` from P1 commit `9539352f66f2db2cc26b1c393e67212a359b60c9` gave results within 8.33e-17 of Julia across 53 chi-bar-square and variance-LRT cases.

Package-test shard 1/64 reached `test/test_bridge_x.jl` and was stopped at the six-minute estimate without a result.

## 6. Tests of the Tests

A same-version R package installed in a second library reproduced the false acceptance before the change. The fixed guard rejected that combination and accepted the correctly pinned installation. The old diagnostic reached a fit sentinel without a package marker, even with the correct source blob. The fixed diagnostic stopped for absent and mismatched build markers and reached the sentinel with the correct marker.

## 7a. Issue Ledger

#1652 advanced. The original filename and fixture-root expansion from #1653 is already on main. This pass adds discovery by pin outside the original tool filename pattern and fixes one uncovered runner. #2291 and #2281 already have active PRs.

## 8. Consistency Audit

The fixture census and the legacy script fingerprint checks both ran. The discovery test accounts for four scripts covered by historical fingerprints, the D5 script tied to its run commit, and the campaign runner with its own source check.

## 9. What Did Not Go Smoothly

The existing Totoro connection refused new sessions. The Mac R version could not load the available TMB binaries. The coefficient runner was exercised with a synthetic package and the exact P1 source blob.

The after-task structure check passed. The repository-wide ledger check stopped at an older gate under `.unlazy/totoro-t4-p6-grid` that has no gate ID.

## 10. Known Residuals

The historical D5 runner still relies on its supplied library path. Replacing that runner requires a new run and receipt. A script without a P1 name or any source clue still needs an explicit declaration such as `# gllvm-parity-tag: P1`.

## 11. Team Learning

Test provenance with two installations of the same package version. A version check alone cannot detect a pointer to the wrong build, and a matching source checkout says nothing about the namespace R already loaded.

Memory receipt: The brain lookup returned the GLLVM project state and the exact-reference decision D-294. That decision determined the commit checked by the runner. The Julia-specific route lookup had no manifest, so I used the twin project's manifest and the Julia repository's instructions. The per-file lane lease and the Wave 76 exclusion list determined which files I could edit.

Golden Set: This change exercises the repository's existing #825 guard and its historical fingerprint checks. The brain-wide Golden Set was outside the scope of this fixture change.

## 12. Cross-Product Coverage

The change covers P1 R fixture discovery and the package identity check used before generating coefficient diagnostics. It does NOT cover a full fit from the compiled P1 package, new estimator behavior, or a regenerated D5 receipt.

Rose verdict: PASS WITH NOTES. The focused checks passed and the compiled R fit and full Julia suites remain unverified.
