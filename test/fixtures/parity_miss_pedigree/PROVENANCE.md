# parity_miss_pedigree fixture provenance

- **Scorecard row:** `miss_pedigree` (was `MISSING_IN_JULIA` on PR #1649).
- **Generator:** `gen_pedigree_oracle.R` (sources `gllvmTMB` `R/pedigree-precision.R` and `R/animal-keyword.R`).
- **Outputs:** `oracle.json` (canonical R write); `oracle.toml` (Julia stdlib read for `julia --project=.` core runs).
- **Pedigree:** 12 individuals, unknown parents (`NA`/`0`), half- and full-sib structure, inbreeding at `i12` (sire `i9`, dam `i6`).
- **Seed:** deterministic construction (no RNG).
- **Regenerate:**
  ```sh
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 R_LIBS_USER=~/R/library
  Rscript test/fixtures/parity_miss_pedigree/gen_pedigree_oracle.R /path/to/gllvmTMB test/fixtures/parity_miss_pedigree/oracle.json
  ```
  Then convert JSON → TOML with `julia --project=test` using the same pattern as `test/fixtures/convert_gllvmtmb_anova_fixture_to_toml.jl` (null → `"NA"`).