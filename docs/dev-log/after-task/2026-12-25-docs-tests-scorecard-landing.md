# After task: eleven docs and test pull requests landed on one branch

Date: 2026-12-25. Refs #1263 #1343 #1359 #1405 #1591 #1647 #1657 #1659 #1660 #1701 #1951, #1649, #1294, #1824. Base `97ad4f575`.

## What changed

- Each pull request is merged with its own commits, followed by a repair commit where its text or tests no longer matched main. The merge and repair messages say what was repaired.
- `fit_gllvm` refuses `K = true` or `K = false` on the per-column and Multinomial routes too (refs #1294, #1291). This is the only change to a fitting function, and it changes no estimate.
- `docs/dev-log/parity-scorecard/` is on main for the first time: PRs 1649, 1657 and 1659 joined, with a new dated run. See its `DECISIONS.md`, 25 December.

## Evidence

Totoro, Linux x86_64, Julia 1.10.12 and 1.13.1, one thread per process, `--check-bounds=yes`.

- 76 test files named by the changes, run one at a time: 76 pass on both versions. `test_docstring_bare_underscore_emphasis.jl` failed at first for two newer docstrings, which were then corrected. `test_destination_b_a4_s4_fixed_coordinate_evaluator.jl` starts Julia in the package folder, so it needs that folder to be instantiated; with that, 45 of 45 pass on both.
- The source files were compared with the base as syntax trees without docstrings: only `src/GLLVModels.jl` (one new include) and `src/families/fit_gllvm.jl` differ.
- The R fixture of #1660 was generated again with the `kernel-helpers.R` of gllvmTMB (identical at c6a2bce and 77fe55fa5): the same values.
- Scorecard: 249 rows, PASS 206, FAIL 7.

## Limits

- Not run: the full test suite, the Documenter build, macOS and Windows.
- `ext_slope_sd_ci` needs open PR 2065.
- The band of 4 Monte Carlo standard errors in four scorecard rows awaits Shinichi.
