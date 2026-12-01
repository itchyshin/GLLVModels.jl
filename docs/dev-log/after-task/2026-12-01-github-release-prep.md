# After Task: GitHub release candidate v0.3.0

## 1. Goal

Prepare the first GitHub Release changelog for the current v0.3.0 source without submitting to Julia General.

## 2. Implemented

The six merged news fragments are folded into CHANGELOG.md under a dated v0.3.0 heading. Project.toml already declares 0.3.0. Production code and tests are unchanged.

## 3a. Decisions and Rejected Alternatives

Keep this as a GitHub release candidate and do not submit it to Julia General.
No production change is added to the release notes branch. Assumption made
without asking: retain 0.3.0 as the version already declared in Project.toml;
if that version choice is wrong, change Project.toml and CHANGELOG.md together
before any tag.

## 4. Files Touched

- CHANGELOG.md: folded notes and release heading.
- Six consumed files under news/.
- docs/dev-log/check-log.md.
- This report.

### Test Scope

None. Production and test source did not change. The release-worktree
DocumenterVitepress preview on Julia 1.10.12 exited 0; log SHA-256
`31ee9df912a0f5c44512746e8b974843aafc622698afdf21d149b0242e8ff5fb`.
The local build reports local-deploy, package.json, and chunk-size warnings.

### Benchmark Numbers

N/A. No hot path changed.

### R-Parity Verdict

N/A for this release-note-only change. The package-wide R bridge parity programme remains incomplete and is a release blocker.

### JET / Allocs / Aqua Verdicts

- JET: not rerun; production source is unchanged.
- Allocs: not rerun; no hot path changed.
- Aqua: current-main CI passed; candidate CI is pending.

## 5. Checks Run

- news/fold_news.py dry run: 6 fragments listed.
- news/fold_news.py --write: 6 fragments folded.
- Version and release-heading consistency: PASS.
- Placeholder scan: PASS.
- git diff --check: PASS.
- Current-main Julia 1.10 and Julia CI shards plus Documenter: PASS on ecbe7d85d3e22abb16339a526e24cc51de6baaa9.
- Candidate local-preview DocumenterVitepress build: PASS, exit 0 with the
  documented local-build warnings above.
- Current-main tests and CI: PASS on the source-identical release candidate.
- The corrected root changelog preview and final release signoff remain
  pending. The current PR check at b830133a passed the wrong-close guard;
  Documenter and parity path checks were skipped by path filters.

## 6. Tests of the Tests

No tests changed. The prior-table runtime and derivative checks are source-bound
to earlier validated implementation commits, not to this documentation-only
release branch. Exact-candidate DocumenterVitepress validation passed locally;
the issue ledger, R bridge parity, and release audit remain open.

## 7a. Issue Ledger

- Fixed locally: the root changelog now explicitly documents Normal or
  Student-t priors on named source mean coefficients together with Gamma
  unique-SD priors.
- Exact-candidate DocumenterVitepress preview on Julia 1.12.6: PASS, exit 0.
  Local-deploy, default package.json, and chunk-size notices remain warnings;
  VitePress rendered all pages successfully.
- Open release gates: current capability issue ledger, R bridge parity
  reconciliation, documentation review, and final Rose audit.

## 8. Consistency Audit

The changelog identifies v0.3.0, matching Project.toml. The six fragments are
represented in the new heading. The site summary distinguishes Binomial
coefficient/loading-ridge, Gaussian residual-SD, and explicit Gaussian
source/Psi routes. The root changelog now also states that explicit Gaussian
source fits accept Normal or Student-t priors on named mean coefficients,
including with Gamma unique-SD priors. Rose identified this omission; the
local documentation preview must be rerun on the corrected candidate. The
older v0.3.0 changelog section is preserved. No release claim was added to
README.

## GitHub Issue Maintenance

No issues were changed. The true-parity board still records open items.

## 9. What Did Not Go Smoothly

The project release gate is broader than the generalized-prior slice. Its current status still requires an up-to-date issue ledger, R bridge parity reconciliation, documentation review, and Rose approval.

## 11. Team Learning

Keep a GitHub-only package release separate from Julia General, while retaining the package's source-bound parity and documentation gates.

## 10. Known Residuals

- The true-parity board remains IN PROGRESS.
- Current release instructions explicitly gate tags on the issue ledger, R bridge parity, documentation review, and Rose audit.
- Corrected root changelog preview, changelog-branch GitHub checks, and final audit are pending.
- No tag, GitHub Release, or registry submission was made.

### Known Limitations

This changelog candidate does not claim package-wide R parity, calibrated coverage, or completion of the broader parity campaign.

### Next Command

Reconcile the current parity ledger and R bridge evidence against ecbe7d85d3e22abb16339a526e24cc51de6baaa9, then obtain Rose signoff before any tag.

## 12. Cross-Product Coverage

This release-note branch covers the v0.3.0 changelog, including the prior
routes already on main. It does NOT cover new production prior code, complete
R bridge parity, calibrated coverage, or closure of the broader true-parity
programme. No Julia General submission is in scope.

Memory receipt: canonical operating contract and repository instructions were
read. `route.py` found no worktree-specific LOAD-FIRST manifest, so no routed
memory note was used. Golden Set: not applicable because no model or test
behavior changed.

### Rose Verdict

FAIL: release signoff is blocked by the incomplete parity ledger and pending audit.
