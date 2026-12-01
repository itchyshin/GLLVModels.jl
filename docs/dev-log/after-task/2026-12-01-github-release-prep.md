# After Task: GitHub release candidate v0.3.0

## Goal

Prepare the first GitHub Release changelog for the current v0.3.0 source without submitting to Julia General.

## Implemented

The six merged news fragments are folded into CHANGELOG.md under a dated v0.3.0 heading. Project.toml already declares 0.3.0. Production code and tests are unchanged.

## Mathematical Contract

Not applicable. This phase changes release notes only.

## Files Changed

- CHANGELOG.md: folded notes and release heading.
- Six consumed files under news/.
- docs/dev-log/check-log.md.
- This report.

## Tests Added

None. Production and test source did not change. The release-worktree
DocumenterVitepress preview on Julia 1.10.12 exited 0; log SHA-256
`31ee9df912a0f5c44512746e8b974843aafc622698afdf21d149b0242e8ff5fb`.
The local build reports local-deploy, package.json, and chunk-size warnings.

## Benchmark Numbers

N/A. No hot path changed.

## R-Parity Verdict

N/A for this release-note-only change. The package-wide R bridge parity programme remains incomplete and is a release blocker.

## JET / Allocs / Aqua Verdicts

- JET: not rerun; production source is unchanged.
- Allocs: not rerun; no hot path changed.
- Aqua: current-main CI passed; candidate CI is pending.

## Checks Run

- news/fold_news.py dry run: 6 fragments listed.
- news/fold_news.py --write: 6 fragments folded.
- Version and release-heading consistency: PASS.
- Placeholder scan: PASS.
- git diff --check: PASS.
- Current-main Julia 1.10 and Julia CI shards plus Documenter: PASS on ecbe7d85d3e22abb16339a526e24cc51de6baaa9.
- Candidate local-preview DocumenterVitepress build: PASS, exit 0 with the
  documented local-build warnings above.
- Current-main tests and CI: PASS on the source-identical release candidate.
- Changelog-branch GitHub checks and release signoff: pending.

## Consistency Audit

The changelog identifies v0.3.0, matching Project.toml. The six fragments are
represented in the new heading. The site summary distinguishes Binomial
coefficient/loading-ridge, Gaussian residual-SD, and explicit Gaussian
source/Psi routes. The older v0.3.0 changelog section is preserved. No release
claim was added to README.

## GitHub Issue Maintenance

No issues were changed. The true-parity board still records open items.

## What Did Not Go Smoothly

The project release gate is broader than the generalized-prior slice. Its current status still requires an up-to-date issue ledger, R bridge parity reconciliation, documentation review, and Rose approval.

## Team Learning

Keep a GitHub-only package release separate from Julia General, while retaining the package's source-bound parity and documentation gates.

## Remaining Risks

- The true-parity board remains IN PROGRESS.
- Current release instructions explicitly gate tags on the issue ledger, R bridge parity, documentation review, and Rose audit.
- Changelog-branch GitHub checks and final audit are pending.
- No tag, GitHub Release, or registry submission was made.

## Known Limitations

This changelog candidate does not claim package-wide R parity, calibrated coverage, or completion of the broader parity campaign.

## Next Command

Reconcile the current parity ledger and R bridge evidence against ecbe7d85d3e22abb16339a526e24cc51de6baaa9, then obtain Rose signoff before any tag.

## Rose Verdict

FAIL: release signoff is blocked by the incomplete parity ledger and pending audit.
