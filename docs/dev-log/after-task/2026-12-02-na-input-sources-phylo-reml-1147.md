# After Task: Named ArgumentError for missing/NaN on sources, phylo_latent and reml (refs #1147)

## Goal

`fit_gaussian_sources`, `fit_phylo_latent_gllvm` and `fit_gaussian_reml` throw a typed `ArgumentError` naming the first missing or NaN cell, instead of a `MethodError`. A `Union{Missing,T}` matrix with nothing missing fits like the plain matrix.

## Implemented

`_complete_response` in `src/na_input.jl` runs `_refuse_na_response` (same message as `em_fa`) and copies a Union eltype with nothing missing to a concrete real matrix. `fit_gaussian_sources` and `fit_phylo_latent_gllvm` gain a `AbstractMatrix{<:Union{Missing,Real}}` forwarding method; their `AbstractMatrix{<:Real}` methods also refuse NaN/Inf by cell. `fit_gaussian_reml` uses `_complete_response` in the body (it already accepted `AbstractMatrix`). The duplicate `_refuse_missing_gaussian_reml` helper is dropped; reml missing text is still the `_refuse_na_response` string pinned by `test/test_mask_unsupported_routes_1217.jl`. Existing `test/test_na_input_maskless_gaussian.jl` expectations were not moved (`union_fits` stays `false` for reml).

## Mathematical Contract

N/A — input validation only. Likelihood, packing and Λ orientation are unchanged.

## Files Changed

- `src/na_input.jl`: `_complete_response`; Union forwarding method for `fit_gaussian_sources`.
- `src/source_fit.jl`: NaN/Inf refusal on the Real method.
- `src/phylo_latent.jl`: NaN/Inf refusal on the Real method; Union forwarding method.
- `src/reml.jl`: `_complete_response` in place of the local missing helper.
- `src/families/fit_gllvm.jl`: drop `_refuse_missing_gaussian_reml` (na_input is on main).
- `test/auto/test_na_input_sources_phylo_reml_1147.jl`: new auto test.
- `news/na-input-sources-phylo-reml-1147.md`: news fragment.
- `docs/dev-log/check-log.md`: this run.
- This after-task report.

## Tests Added

`test/auto/test_na_input_sources_phylo_reml_1147.jl` (24 passed). Clause: malformed-input path; each case was a `MethodError` on main. Neighbors: `test_na_input_union_eltype_1252.jl` 22, `test_na_input_maskless_gaussian.jl` 23, `test_reml.jl` 23, news fragments 9.

## Benchmark Numbers

N/A — no hot-path change. The check runs once at fitter entry.

## R-Parity Verdict

Parity: N/A — change does not touch the parity surface. No R comparison; this is input validation.

## JET / Allocs / Aqua Verdicts

- JET: not run (input-validation only).
- Allocs: N/A.
- Aqua: not run (`Pkg.test` not run).

## Checks Run

Julia 1.10.14, `JULIA_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`.

```
julia --project=. --threads=1 --startup-file=no -e 'using Test; include("test/auto/test_na_input_sources_phylo_reml_1147.jl"); include("test/auto/test_na_input_union_eltype_1252.jl"); include("test/test_na_input_maskless_gaussian.jl"); include("test/auto/test_news_fragments.jl")'
```

NA input on sources, phylo_latent and reml (#1147) | 24 passed, 0 failed, 23.6s
Union eltype input on em_fa and fit_coevolution_gaussian (#1147) | 22 passed, 0 failed, 4.3s
NA input on maskless Gaussian fitters (#1147) | 23 passed, 0 failed, 12.4s
news fragments | 9 passed
WALL 50.321 sec

```
julia --project=. --threads=1 --startup-file=no -e 'using Test; include("test/test_reml.jl")'
```

Gaussian REML | 23 passed, 0 failed, 32.5s
WALL 33.504 sec

Full `Pkg.test` not run.

## Consistency Audit

`rg "fit_gaussian_sources|fit_phylo_latent_gllvm|fit_gaussian_reml" src/na_input.jl src/source_fit.jl src/phylo_latent.jl src/reml.jl`: forwarding methods and `_complete_response` only. No capability-matrix or parity claim changed. Existing maskless-Gaussian test still records reml `union_fits = false` (that file's contract is unchanged; the new auto test is the Union-complete fit).

## GitHub Issue Maintenance

No issue comment, close, or assignment. Draft PR uses `refs #1147` only.

## What Did Not Go Smoothly

`AbstractMatrix{<:Real}` does not accept `Union{Missing,T}`, so a body check never ran. The forwarding method is the same pattern already used in `fit_gllvm.jl` for other Real-typed fitters. Widening the signatures to `AbstractMatrix` would also accept `Matrix{Any}` and was not done.

## Team Learning

When a fitter is typed `AbstractMatrix{<:Real}`, missing-cell checks in the body are unreachable; add a Union method that refuses then converts.

## Remaining Risks

- Other Real-typed fitters already have Union methods in `fit_gllvm.jl`; this PR is the three named remaining #1147 cases only.
- `test/test_na_input_maskless_gaussian.jl` still has `union_fits = false` for reml; that expectation was not moved. The new auto test is what asserts the Union-complete reml fit.

## Known Limitations

These three fitters still have no `mask`. Missing cells are refused, not dropped.

## Next Command

None for this slice.

## Rose Verdict

Rose verdict: PASS WITH NOTES — three remaining #1147 fitters only; no mask feature; existing maskless-Gaussian reml `union_fits` flag left as on main.
