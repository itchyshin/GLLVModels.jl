# ZIB: a species with only zeros is not converged (#2348)

## 1. Goal

Give `fit_zib_gllvm` and `fit_zib_gllvm_cov` the warning and `converged = false` verdict that the ZIP fitters have had since #1464.

## 2. Implemented

- Both fitters warn once and report `converged = false` when a species has no non-zero count. Estimates, `loglik` and iterations are unchanged.
- Both take `_warn_zero_columns`, as the ZIP fitters do. The ZIB bootstrap refit passes `false`.
- Docstrings and a news fragment.

## 3. Checks

`test/test_issue_2348_zib_converged.jl` passes and fails without the source change. 27 related test files ran; the one failure is in `test/auto/test_news_fragments.jl`, on `news/aireml-contrast-closed-form-2172.md`, not touched here. Julia 1.11, Linux, one thread.

## 4. Follow-up

The full `Pkg.test()` and a Rose audit were not run.
