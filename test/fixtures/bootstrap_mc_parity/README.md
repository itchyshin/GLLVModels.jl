# bootstrap_mc_parity

R side of the bootstrap Monte Carlo parity test (`test/auto/test_bootstrap_mc_parity.jl`, refs #1649,
scorecard rows `ext_bootstrap_Sigma` and `ext_confint_bootstrap`). Versions, seeds, commands and checksums
are in `PROVENANCE.md`.

- `gauss_y.csv`: 150 units by 5 traits, the scorecard `gauss` dataset. `gen_gauss_y.R` regenerates it.
- `r_point_est.csv`: `Sigma_B` at the R fit (upper triangle, column-major), 12 significant digits.
- `r_per_seed.csv`: per-seed statistics of `gllvmTMB::bootstrap_Sigma(n_boot = 999, seed = 1..150)`:
  type-7 2.5% and 97.5% percentiles, standard deviation and mean of the draws, for each of the 15 entries,
  rounded to 7 significant digits (the test's Monte Carlo error is about 1e-2 bootstrap SD, so the
  rounding, at most 5e-7 relative, has no effect).
- `make_r_reference.R`: regenerates the two R files.

Regenerating `r_per_seed.csv`:

- It takes about 35 minutes per 30 seeds on one core. The committed file was made as five 30-seed
  processes (`Rscript make_r_reference.R 1 30 a.csv`, `31 60 b.csv`, ..., `121 150 e.csv`) whose outputs
  were row-bound by hand in seed order under one header. The script does not do that binding step.
- When an output name is given, `r_point_est.csv` is not written; run the script without arguments (all
  150 seeds in one process) to write both files.
- The result is reproducible approximately, not bit for bit: seeds 1 and 2 regenerated on the same machine
  agreed with the original 12-digit values to 9e-8. After rounding to 7 digits a few values can differ in the
  last digit.
- The file was first written at 12 significant digits and rounded to 7 afterwards (`'%.7g'`, equal to
  R's `signif(x, 7)` here); the script now rounds with `signif(x, 7)` itself.

The random streams of R and Julia differ, so only distribution-level agreement is tested; see the header
of the test file for the rule.
