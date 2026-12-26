# PROVENANCE: bootstrap_mc_parity

Generated values only. No gllvmTMB source is copied into this fixture.

| Item | Value |
| --- | --- |
| Data | `gauss_y.csv`, the parity scorecard `gauss` dataset: Gaussian, p = 5 traits, n = 150 units, K = 1, seed 101 |
| Data generator | `Rscript gen_gauss_y.R` (this directory); cut down from `docs/dev-log/parity-scorecard/sim_data.R` on branch `claude/gllvm-drivers-1204`, commit `2fbd7f0fb25ccb0ea28bcec000c3208d6784abe4` (not on main) |
| Data check | `gen_gauss_y.R` output equals the committed file to 9e-17 (max abs difference, R 4.6.1, Totoro, 2026-12-21); same values, a few differ in the 15th printed digit, so not byte for byte |
| R reference generator | `Rscript make_r_reference.R` (this directory; see README for the five 30-seed processes) |
| R | 4.6.1 (2026-06-24), OpenBLAS (openmp build), Totoro (Linux x86_64) |
| gllvmTMB | 0.8.0, installed from a source build packaged 2026-11-16 22:04:49 UTC; its DESCRIPTION records no git commit |
| TMB | 1.9.25 |
| Threads | `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` |
| R seeds | `bootstrap_Sigma(..., n_boot = 999, seed = s)` for s = 1..150 |
| Model | `value ~ 0 + trait + latent(0 + trait \| site, d = 1, unique = FALSE)`, `gllvmTMBcontrol(n_init = 1L)` |
| Made | 2026-12-21; `r_per_seed.csv` rounded from 12 to 7 significant digits the same day |
| Reproducibility | approximate: regenerated seeds 1 and 2 agree with the 12-digit originals to 9e-8 |

sha256 of the committed files:

```
e3759405ddc4f79bfb131fb11cbae5d84e637121671e733d1da894cac756a3b9  gauss_y.csv
5b288e8f10bd481b2a659301b1ef52f963641bead8e8a70425f6486615b93611  r_per_seed.csv
b0397401687c5bcaa8df4035c75c5489465c2efd590832335d48b14044926f94  r_point_est.csv
```
