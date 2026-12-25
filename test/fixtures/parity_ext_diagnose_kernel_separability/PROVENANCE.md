# PROVENANCE — `ext_diagnose_kernel_separability`

- **Scorecard row:** `ext_diagnose_kernel_separability` (refs #1649)
- **gllvmTMB Git SHA:** `c6a2bced70daa1b8cdf2e1fa7679a5ec3fe4d4d9` (scorecard pin `c6a2bce`)
- **Generator:** `generate_gllvmtmb_kernel_separability_fixture.R`
- **R invocation:** sources `R/kernel-helpers.R` from that checkout (pure R; the same functions as
  `gllvmTMB::diagnose_kernel_separability` / `make_cross_kernel` at the pinned commit)
- **Comparison:** `test/auto/test_parity_ext_diagnose_kernel_separability_1205.jl` builds the same
  two kernel pairs with Julia's `make_cross_kernel` and compares the similarity, class and
  recommendation of `diagnose_kernel_separability(K1, K2)` with these values.
- **Regenerate:**
  ```sh
  export GLLVMTMB_SRC=/path/to/gllvmTMB  # checkout at c6a2bce
  Rscript test/fixtures/parity_ext_diagnose_kernel_separability/generate_gllvmtmb_kernel_separability_fixture.R
  ```
