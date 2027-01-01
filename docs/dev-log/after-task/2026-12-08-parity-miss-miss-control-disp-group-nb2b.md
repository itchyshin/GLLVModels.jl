# After-task: miss_miss_control disp_group — NB2 finite-dispersion pin + inventory

Date: 2026-12-08. Lane 77, carry-forward on the existing stacked draft #1695 (branch `cursor/parity-1207n-disp-group-bb3c`, parent #1671). New normal commits on top; no history rewrite.

## Goal

Pin NB2 `phi.t1` on a dataset where the dispersion is well away from the Poisson limit (the first NB2 fixture sits on the boundary and keeps `phi.t1` unasserted), and inventory every `miss_control()` option and every family where gllvmTMB supports per-trait dispersion together with missing data.

## Implemented

Tests and fixtures only. No `src/` change, no existing pin / tolerance / default touched.

- New fixture `nb2b` (seed 1717): larger counts and moderate overdispersion so all three per-trait dispersions estimate finite (R φ = 2.526, 3.856, 5.054), far from the Poisson limit. New generator `generate_miss_miss_control_disp_group_nb2b.R`, data, R estimates, Julia shared baseline, PROVENANCE section.
- New testset in `test/auto/test_parity_miss_miss_control_disp_group.jl` pins all three NB2 phi and their SEs on `nb2b` (nothing skipped). The first NB2 fixture (`nb2`) keeps `phi.t1` / `se.log_phi.t1` unasserted, unchanged.

## Numeric evidence (nb2b)

Comparator `|a-b| <= 1e-6 + 1e-4*max(|a|,|b|)`. Laplace vs Laplace. 25/25 inside the comparator. Max abs `1.199e-4` (`phi.t2`, rel `3.11e-5`); max rel `7.998e-5` (`se.log_phi.t3`). logLik abs `7.32e-9` (Julia `-543.3272224553`, R `-543.3272224626`). phi = 2.526 / 3.856 / 5.054 on both sides.

## Inventory (R behaviour verified in the VM)

`miss_control()` options with `mi(x)` missing predictors present (nb2b data, no missing responses):

- `response = "drop"` (default) + `predictor = "model"`: fits, logLik `-543.3272`.
- `response = "include"` + `predictor = "model"`: fits, logLik `-543.3272` (identical). **gllvmTMB does NOT error** on an explicit `response=` with missing predictors — the drmTMB "must error" decision is NOT mirrored by gllvmTMB, so it must NOT be added to Julia.
- `predictor = "fail"` with missing `x`: error (`mi()` terms require `predictor = "model"`).
- `engine = "em"` / `"profile"`: error (reserved names). `engine = "laplace"`: OK.
- `estimator = ...`: refused.

Response families with per-trait dispersion + `mi(x)` in gllvmTMB: nbinom2 (fits, logLik `-543.33`), nbinom1 (fits, `-544.32`), Gamma, Beta, tweedie (fits, `-293.46`), lognormal, student (fits, `-575.66`), plus betabinom / truncnb2 / delta_* per `dispersion-trait-map.R`.

Julia `fit_gllvm_mi` supports Poisson, Binomial, NB2, Gamma, Beta. Of the dispersion families it covers NB2, Gamma, Beta — all three now pinned on `mi(x)` + `disp_group = :species` (NB2 on the `nb2b` draw). NB1 / tweedie / lognormal / student / betabinom / delta_* are gllvmTMB-supported but absent from `fit_gllvm_mi`; adding any is an engine + ADEMP slice, out of scope for a tests+fixtures PR (DECISIONS in the PR comment).

## Checks run

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4`, Julia 1.10.10.

- `test/auto/test_parity_miss_miss_control_disp_group.jl`: 174 passed (was 132; +42 for nb2b), 0 failed.
- Neighbours: `test/auto/test_parity_miss_miss_control_disp.jl` 65; `test/test_mi_fitter.jl` 5; `test/test_missing_predictor_dispersion.jl` 5 + 5 + 5. 0 failed.
- Full `Pkg.test`, Aqua, JET not run.

## Rose verdict

PASS WITH NOTES — the new NB2 cell is pinned on every quantity including all three phi; no src/default/tolerance change; full suite / Aqua / JET not run; NB1/tweedie/lognormal/student remain Julia engine gaps (DECISIONS).
