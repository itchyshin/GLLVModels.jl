# 2026-12-05 — numeric drivers for ext_slope_sd_ci and ext_profile_phylo_signal

## Claim

Scorecard rows `ext_slope_sd_ci` and `ext_profile_phylo_signal` (both `NOT_RUN` on Claude A's scorecard at `572b85b1b` and still `NOT_RUN` at `fea0d42d1`) now have a committed gllvmTMB fixture and a Julia driver. No Julia source change. Neither row meets the scorecard comparator, because the two engines do not estimate the same parameter.

## Files

- `test/fixtures/parity_ext_slope_phylo_1205/` — data, R numeric outputs, `generate.R`, `PROVENANCE.txt`. Regenerating with that script reproduced every CSV and the Newick file byte-for-byte.
- `test/auto/test_parity_ext_slope_phylo_1205.jl` — loads the fixture, refits the Julia functions, checks shape and finiteness, and prints the cross-engine diffs. It does not assert the diffs.
- No edit under `src/`.

## Calls

R (`TMB::openmp(1)` before either fit; `n_init = 1`, `se = TRUE`):

- `slope_sd_ci(gllvmTMB(value ~ 0 + trait + (0 + trait):x + latent(0 + trait + (0 + trait):x | individual, d = 1, unique = FALSE), data, trait = "trait", unit = "individual", unit_obs = "session_id"))`
- `profile_ci_phylo_signal` / `profile_phylo_signal` / `profile_ci_total_variance(..., tier = "phy")` on `phylo_indep(0 + trait | species, tree) + indep(0 + trait | species)` and on `phylo_latent(species, d = 1, tree, unique = TRUE) + indep(0 + trait | species)`, both with `unit = "site"`, `cluster = "species"`.

Julia, same data:

- `fit_gaussian_random_slope(Y, grouping, Z; K = 1)` then `slope_sd_ci` (`Y` is 2 traits × sessions, `Z = [1 x]`).
- `fit_gaussian_gllvm(Y; K = 1, has_phy_unique = true, Σ_phy = C2)` on trait `t1` at tips `sp1` and `sp2` (the fitter requires `n_sites ≥ p`, and this design has 4 sites), then `profile_ci_phylo_signal`, `profile_phylo_signal`, and `profile_ci_total_variance`.

## Numeric result

Comparator `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`.

- `ext_slope_sd_ci`: FAIL. Julia shared slope SD `0.597724848033503`, interval `(0.4135755479530104, 0.8638687555998044)`, method `transformed_wald` on the log SD. R trait slope SDs `0.699319125123928` and `0.54683739250518`, method `wald_log_scale_adreport`. Largest gap is the t1 upper endpoint: abs `0.1692073055521457`, rel `0.16378978461999016`.
- `ext_profile_phylo_signal`: FAIL if the numbers are placed side by side. Julia species-1 H² `0.49015426481248175` (profile, boundary, interval `(0, 0.9935675854211605)`). R trait H² is about `0` or `1` (Wald fallback, or a boundary profile). Largest H² gap abs `0.5098457331728004`. Julia `profile_phylo_signal` estimates signed `sigma_phy[1] = 0.3885663626693363`, not H². Julia total variance `0.15704944609645982` versus R's phy-tier totals `0.0178602950774742` and `0.0631578011742649`.

## Versions

- Julia 1.10.14. GLLVModels source under comparison is `main` `dc132ec95` (this change adds tests only).
- R 4.3.3. gllvmTMB 0.9.0, git `c6a2bced70daa1b8cdf2e1fa7679a5ec3fe4d4d9`. ape 5.7.1. TMB 1.9.10.
- `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `JULIA_NUM_THREADS=4`.

## Tests

`julia --project=. --startup-file=no test/auto/test_parity_ext_slope_phylo_1205.jl`: 172 passed, 0 failed, 43.3s.

`test/test_api_stability.jl` is not in this repository. This change exports nothing.

JET, Aqua, and the full suite were not run. No likelihood or export surface moved.

## Rose verdict

Rose verdict: PASS WITH NOTES — tests and fixtures only; the two rows stay not comparable; no tolerance, default, or API change; no capability-matrix promotion.

## Next

Leave both rows off the PASS list until a shared estimand is specified. The recommendation is in the PR `DECISIONS proposal`.
