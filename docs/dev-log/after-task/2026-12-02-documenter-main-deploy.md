# After Task: Restore the main documentation deployment

## 1. Goal

Publish the checked GLLVModels.jl documentation after a successful main-branch build, including when the pull-request-only path filter is skipped.

## 2. Implemented

The `Documenter deploy` job now runs when the `Documenter` build succeeds, even if the build's skipped `changes` dependency would otherwise propagate a skip. Canceled workflows and builds that fail, are drafts, or are filtered out remain non-deploying.

## 3a. Decisions and Rejected Alternatives

Keep the existing file-based pull-request optimization. Add a `!cancelled()` condition plus a successful-build check to the dependent deploy job rather than removing the path filter or running a documentation deployment after a failed or canceled build.

## 4. Files Touched

- `.github/workflows/Documenter.yml`: deploy condition.
- `docs/dev-log/check-log.md`: verification record.
- `AGENTS.md`: current phase snapshot.
- This after-task report.

### Test Scope

No package source or tests changed. Workflow syntax and condition checks only. The merge-triggered deployment is still required to prove publication on main.

## 5. Checks Run

- Main Documenter run `46783324804` on `5af3cdf`: build passed; deploy skipped.
- Current GitHub Pages state was checked read-only. A separate Pages run succeeded, but its generated commit does not identify the source revision, so it does not prove the current main documentation was deployed.
- Workflow validation: Ruby Psych YAML parse and exact deployment-condition assertion passed; `git diff --check` passed. `actionlint` is unavailable locally, so the PR workflow run remains the platform-level validation.
- Main-site deployment after merge: pending.

## 6. Tests of the Tests

No package tests changed. The final check must verify both sides of the condition: successful build with a skipped `changes` job deploys; a failed or skipped build does not.

## 7a. Issue Ledger

N/A. No issue or parity row was changed.

## 8. Consistency Audit

The build condition remains unchanged. The deploy job is enabled only by a successful build result. No package capability or parity statement changed. The separate v0.3.0 release gates remain open.

## GitHub Issue Maintenance

No issue action.

## 9. What Did Not Go Smoothly

The main documentation build reported success while the dependent deploy job was skipped. The older independent Pages deployment could not be bound to the current main source.

## 11. Team Learning

When a job intentionally overrides a skipped dependency, each downstream job must also state its status condition explicitly; otherwise the skipped ancestor can still suppress required work.

## 12. Cross-Product Coverage

Only the GLLVModels.jl GitHub Pages deployment workflow is covered. R package pkgdown deployments are separate and are not changed here.

### Known Residuals

- The focused PR must pass its workflow and documentation checks.
- The merged main commit must produce a successful Documenter deploy.
- GLLVModels v0.3.0 remains gated by the capability issue ledger, current R-bridge parity reconciliation, documentation review, and final Rose audit.

### Rose Verdict

Pending the exact-head PR review and source-bound main deployment.
