# PROVENANCE — `ext_diagnose_kernel_separability`

- **Scorecard row:** `ext_diagnose_kernel_separability` (refs #1649)
- **gllvmTMB Git SHA:** `c6a2bced70daa1b8cdf2e1fa7679a5ec3fe4d4d9` (scorecard pin `c6a2bce`)
- **Generator:** `generate_gllvmtmb_kernel_separability_fixture.R`
- **R invocation:** sources `R/kernel-helpers.R` from that checkout (pure R; identical to
  `gllvmTMB::diagnose_kernel_separability` / `make_cross_kernel` for the pinned commit)
- **Julia invocation:** `generate_julia_kernel_separability_fixture.jl` (same fixture TOML)
- **Environment:** `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`; Julia `JULIA_NUM_THREADS=4`
- **Seed:** Julia cases use seeds 15, 150 as in `test/test_diagnostics.jl`
- **Regenerate:**
  ```sh
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  export GLLVMTMB_SRC=/path/to/gllvmTMB  # checkout at c6a2bce
  Rscript test/fixtures/parity_ext_diagnose_kernel_separability/generate_gllvmtmb_kernel_separability_fixture.R
  julia --project=. test/fixtures/parity_ext_diagnose_kernel_separability/generate_julia_kernel_separability_fixture.jl
  ```