# PROVENANCE — miss_meta_V / block_V

Generated values only. No gllvmTMB source is copied into this fixture.

| Item | Value |
| --- | --- |
| Tool | `Rscript test/fixtures/parity_miss_meta_V/generate_block_V_fixture.R` |
| R | 4.3.3 (2024-02-29) |
| cli | 3.6.6 (user library; `block_V` calls `cli::cli_abort` only on errors) |
| gllvmTMB | itchyshin/gllvmTMB `main` `1763c294b874ef2eb55dac73383d157d5200b7f5` |
| Function | `block_V` in `R/two-stage.R`, sourced from that checkout (`GLLVM_TMB_ROOT`) because the package was not installed |
| Threads | `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` |
| Seed | none (every case is deterministic) |
| Output | `block_V_fixture.toml` |
| Comparator | `abs(a-b) <= 1e-6 + 1e-4*max(abs(a), abs(b))` |

`meta_V` / `meta_known_V` in R are formula markers and return `NULL`. They are not in this numeric fixture. The known-V Gaussian fit (`known_V` / `equalto`) was not generated: that route is not in GLLVModels.
