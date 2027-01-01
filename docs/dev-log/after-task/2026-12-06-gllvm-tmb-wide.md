# After-task: gllvm_tmb_wide (scorecard miss_gllvmTMB_wide)

> Note added when this was merged (2026-12-25). `gllvm_tmb_wide` is private: it is not exported and is not in the README.

Date: 2026-12-06. Branch: `cursor/parity-1205-miss-gllvmtmb-wide-fa07`.

## Claim

`gllvm_tmb_wide` is the Gaussian default of R's `gllvmTMB_wide`: a units × traits matrix is transposed and fitted as per-trait intercepts plus `latent(d)` with the default unique variances, and the Gaussian residual is fixed by gllvmTMB's Q7 rule.

## What landed

- `src/gllvm_tmb_wide.jl`, exported from `src/GLLVModels.jl`.
- `test/test_gllvm_tmb_wide_parity.jl`, included from `test/runtests.jl`.
- Docstring, `docs/src/api.md`, and a README paragraph. The export is marked experimental. The repository has no `API_STABLE` / `API_EXPERIMENTAL` list.

## What did not land

`traits()` formula LHS, `X` / `formula_extra`, weights, `phylo_vcv`, `REML`, missing-cell drop or include, non-Gaussian families, data-frame input, and standard errors. Extra keywords throw `ArgumentError`.

## Tests

Julia 1.10.14. `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=4`.

`julia --project=. --startup-file=no -e 'include("test/test_gllvm_tmb_wide_parity.jl")'`: 78 passed, 0 failed.

`julia --project=. --startup-file=no -e 'include("test/test_namespace_gaussian_w1_p1.jl")'`: 77 passed, 0 failed.

Aqua, JET, and the full `test/runtests.jl` were not run.

## R pin

Generator `test/fixtures/gen_namespace_gaussian_w1_p1.R`, values `test/fixtures/ns_gauss_w1_p1.toml` section `[wide]`, data `test/fixtures/ns_gauss_p1_data.csv`. gllvmTMB 0.7.1 at `9539352f66f2db2cc26b1c393e67212a359b60c9`, R 4.6.0. The generator's call is `gllvmTMB_wide(Y, d = 2)` on a 200 × 6 matrix. Current gllvmTMB main `79f276a56` still builds `value ~ 0 + trait + latent(0 + trait | site, d = d)` and still applies Q7 (`max(1e-3 * sd(y), 1e-6)` in `R/fit-multi.R`). That main commit was not re-fit here.

Scorecard comparator held. Largest gap is an entry of ΛΛ', absolute difference 5.13e-7, relative difference 4.69e-5.

## Rose verdict

Rose verdict: PASS WITH NOTES — Gaussian default call only; `traits()` and the other `gllvmTMB_wide` arguments are still absent; the numeric pin is the committed 0.7.1 fixture, not a new fit of gllvmTMB main; Aqua, JET, and the full suite were not run.
