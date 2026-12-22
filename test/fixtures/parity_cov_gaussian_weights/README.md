# parity_cov_gaussian_weights

Fixtures for `test/auto/test_parity_cov_gaussian_weights.jl` (row cov_gaussian_weights, refs #1649).

- `gen_gauss_weights.R` regenerates the other two files with gllvmTMB 0.8.0 (R 4.6.1). It is not run by any test.
  The data csv regenerates byte for byte. The toml regenerates only to about 1e-7 relative (the Newton polish
  stops at a slightly different point), far inside the 1e-4 comparator, not bit for bit.
  This adds a second oracle version (0.8.0) next to the 0.9.1 used by PR 1694's own weighted fixtures.
- `gauss_weights_Y.csv` is the 60 x 6 response matrix (SHA-256 pinned in the toml).
- `gauss_weights.toml` holds the weights, the polished gllvmTMB optimum, its variance components and its
  observed-information standard errors, for three weighted `gllvmTMB_wide` fits and one free-sigma probe.
