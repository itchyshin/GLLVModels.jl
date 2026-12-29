# Covariance from a retained cross-lineage kernel

## 1. Goal

Use the fitted kernel in the ordinary Julia covariance workflow and
compare its labeled output and related fixed-kernel profiles with
pinned R.

## 2. Implemented

`predict_cross_covariance(fit; level, ...)` reads the kernel stored on
the named source. It returns the ten R table columns in R's row order.
The caller can supply the kernel and response labels and the fixed
bridge strength already in the matrix. A generic kernel reports
missing bridge strength.

## 3a. Decisions and Rejected Alternatives

The existing explicit-kernel positional method retains its row order
and columns. The new table uses the same covariance computation:
each kernel entry times the fitted shape covariance. Recording
`rho` adds provenance to the table without scaling it a second time.

## 4. Files Touched

The added overload is in `src/r_api_extractors.jl`. The paired and
native tests are in `tools/r_oracle` and `test/auto`. The post-fit
reference, README and paired tutorial describe the fitted-kernel call
and the explicit metadata. The existing source fitter is unchanged.

## 5. Checks Run

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
There were 100 paired covariance assertions and 83 native and
neighboring kernel assertions. The profile and grid interval passed
32 paired checks. A separate probe verified the Julia refusal and R
warning when every refit was unhealthy. Both cross-lineage tutorials
ran in fresh sessions and rendered.

## 6. Tests of the Tests

The covariance comparisons test both the order of the table and
the numerical values by level and response. The full default groups
produce 256 rows. The generic example includes same-side entries
and checks that absent metadata remains missing.

## 7a. Issue Ledger

The ledger has 278 scoped cases on 66 of 284 pinned keys. The
fitted-kernel table extends the existing covariance key. The
sensitivity profile and its interval have new paired cases.

## 8. Consistency Audit

All 16 selected tutorial row labels and metadata fields match.
The largest covariance difference was 5.33e-7. Both engines chose
`rho = -0.8` on the fitted profile grid. The lower endpoint was
the first grid value, with the upper crossing near 0.652.

## 9. What Did Not Go Smoothly

The first R profile probe returned a named vector from its metric
callback. The R interface requires a named list or one-row data
frame. Returning a named list gave the expected residual-scale
column. Julia uses a named tuple for this callback.

## 10. Known Residuals

Julia still requires explicit names and bridge metadata for the
named table. The R profile returns a data frame and can choose an
unhealthy maximizer after warning when every fit is unhealthy.
The native Julia profile refuses that case. Other kernel fit
classes and optional kernel metadata routes need their own tests.

## 11. Team Learning

Use a nonalphabetical set of level and response selectors. A
comparison sorted by key can prove numeric agreement, while the
original row sequence tests whether the table can replace the R
output in positional consumers.

Memory receipt: D-392. Golden Set: selected, full-group and generic
kernel tables, a refused grid point, a bounded interpolation example,
and a fixed grid edge.

## 12. Cross-Product Coverage

The paired evidence covers a rank-three complete Gaussian kernel
source, the stated fixed-kernel likelihood grid, and their tested
public outputs.

`does NOT cover`

Other fit classes, full package-suite validation, final publication
gates, or the held closing-run PRs.
