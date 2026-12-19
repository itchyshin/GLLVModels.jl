# After task: accept the v0.3.0 changelog heading

## Goal

Keep the changelog structure test consistent with the release notes prepared
under the v0.3.0 heading.

## Change

The test now recognizes both `## v0.3.0` and `## GLLVModels.jl v0.3.0`, checks
that exactly one such heading exists, and permits zero or one
Unreleased/Development section above it. The index calculation runs only when
the version heading is present, so a missing heading produces a test failure
without a second exception. Package source and user-facing behavior are
unchanged.

## Validation

- On PR head `2c85c2e4902bf4453aa117c5148370b4be56a315`, GitHub Actions run
  `46807358954` passed seven of eight Julia shards. Shard 4 failed because the
  release heading no longer matched the test's prefix, then errored while
  subtracting from the missing match. The two P1 parity jobs passed.
- The focused test reproduced the failure locally on Julia 1.13.4 before the
  change.
- After the change, `/Users/z3437171/.juliaup/bin/julia --project=.
  test/test_changelog_structure.jl` passed 4/4 on Julia 1.13.4, and
  `/Users/z3437171/.juliaup/bin/julia +1.10 --project=.
  test/test_changelog_structure.jl` passed 4/4 on Julia 1.10.12.

## Remaining validation

The focused result is not a full-suite result. The updated PR head still needs
the complete GitHub CI and Documenter checks before merge. No release tag or
GitHub Release was created.
