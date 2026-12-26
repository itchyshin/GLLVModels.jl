# After-task: fixed-kernel `diagnose_kernel_separability` (2026-12-18)

## Goal

Add the gllvmTMB pre-fit kernel-matrix diagnostic beside the existing fit method. Scorecard row `ext_diagnose_kernel_separability` (16 Dec) was not comparable: R takes two or more kernel matrices and returns an off-diagonal Frobenius similarity; Julia took a fit and returned the smallest principal angle.

## What changed

`diagnose_kernel_separability` now also accepts two or more square numeric matrices (varargs), a vector of matrices, or a `NamedTuple` of matrices. Each kernel is symmetrized with `(K + K') / 2`. Pair similarity is the cosine of the off-diagonal entries, with the same `1e-12` zero-off-diagonal rule and the same `<` class cuts (`near_orthogonal` 0.25, `high` 0.70) as `gllvmTMB::diagnose_kernel_separability` in `R/kernel-helpers.R`. Level names, when supplied, must match and are aligned to the first kernel.

The fit method is the same function body as before: smallest principal angle between `Λ_B` and `Λ_W`, or `separable = missing` when there is no W tier.

## Evidence

Julia 1.10.14.

- `test/auto/test_diagnose_kernel_separability.jl`: 107 passed, 0 failed.
- `test/test_diagnostics.jl` (includes the existing fit-method checks): 117 passed, 0 failed.
- `Test.detect_ambiguities(GLLVModels)`: 0 ambiguities.

`docs/dev-log/check-log.md` and `AGENTS.md` were not edited.

## Rose

Not run. This is a draft. The fit-method claim is unchanged. The new methods match the R helper's formula and class cuts on the unit tests above; that is not a scorecard re-run and not a ledger promotion.
