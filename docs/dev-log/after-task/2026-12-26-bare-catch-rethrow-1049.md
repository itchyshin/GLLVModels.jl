# After task: bare catch blocks rethrow InterruptException

Date: 2026-12-26. Refs #1049.

## What changed

81 bare `catch` blocks in 23 files of `src/` now read `catch caught_err` and rethrow
`InterruptException` first: the phylogenetic fitters, grouped fits, missing-predictor
fits, co-evolution and several post-fit helpers. Other errors are handled as before.

## Evidence

`test/auto/test_bare_catch_interrupt_1049.jl` parses the 23 files and calls one guarded
solve with a matrix that raises the interrupt. It failed before the change. Runs on kohaku,
Julia 1.13 and 1.10.

## Limits

- The remaining bare catches (families, confidence intervals, `twolevel.jl` and a few
  others) are changed by separate work on #1049 and #774, not here.
- The issue also proposes recording the first error on each fit. That adds fields to fit
  types and is not done.
- The 85 `catch e` blocks named in the issue were not audited.
- The full test suite was not run.
