# After task: ten method pull requests landed on one branch

Date: 2026-12-25. Refs #1115 #1128 #1365 #1498 #1713 #1971 #2043 #2111 #2112 #2113. Base `97ad4f575`.

## What changed

- Merged with their own commits, then repaired: #1115, #1128, #1365, #1713, #1971, #2043, #2111, #2113. The merge and repair messages say what was repaired.
- Redone on main's current code: #1498 and #2112. Main already had `confirmatory_lambda`, so only the missing input forms were added.
- No default estimate is meant to change. `predict` and `residuals` of NB2, NB1, GP-1, Beta and Gamma fits now take a `mask` and `missing` cells, which were an error before.
- A review found that whole-number float codes in `group` (`[1.0, 1.0, 2.0, 2.0]`) did not match the names `"1"` and `"2"` in `loads_on`: the call warned and returned a matrix without any constraint. `1`, `1.0` and `"1"` are now one group in both arguments, and `true`, `false` and `nothing` are refused as codes.

## Evidence

Totoro, Linux x86_64, Julia 1.10.12 and 1.13.1, one thread per process, `--check-bounds=yes`.

- 211 test files at `9590ac55a`: all pass on 1.10; on 1.13 only `test_phylo_latent_twin.jl:90` (`fh.converged`) fails, as it does on the base.
- An independent review ran 25 further files at the same commit (among them `test_covariates.jl`, `test_formula.jl` and `test_grouped_cov_predict.jl`): all pass on both versions.
- With the base source, all 14 new or changed test files fail on 1.10.
- After the `confirmatory_lambda` repair, 16 files were run again on both versions and all pass, among them `test_quality.jl`. With the source before the repair, 24 of the 41 checks reached in `test/auto/test_confirmatory_lambda_inputs_2112.jl` fail; now 45 of 45 pass.

## Limits

- Not run: the full test suite, the Documenter build, the parity tests, any numerical comparison with R, macOS and Windows.
- Agreement of `residual_mode = :shared` with R was not measured.
- `getLV` of NB2, NB1, GP-1, Beta and Gamma fits still needs a `Y` without `missing`.
- Left out: the workflow commit of #1713.
