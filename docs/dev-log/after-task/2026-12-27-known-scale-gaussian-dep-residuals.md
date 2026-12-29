# Exact residuals for the known-SD Gaussian unit covariance

## 1. Goal

Match the pinned R exact Gaussian CDF residual report on the complete
known-SD dependent unit model, including wide and long training rows.

## 2. Implemented

Ordinary Julia `residuals` reports conditional exact Gaussian CDF
residuals for this fit. It supports normal and uniform scales.
`diagnostic_table` returns the rows in training input order.
Response filtering preserves the source row numbers.

## 3a. Decisions and Rejected Alternatives

The standardized observation uses its conditional mean and the
known observation SD. The report retains both CDF bounds before
clipping. For a very small SD the implementation obtains the same
standardized residual from the fitted thin SVD. This avoids
amplifying rounding from subtracting nearly equal predictions.

## 4. Files Touched

`src/r_api_dependent_gaussian.jl` defines the method and stabilizes
small-SD residuals. The two runners named
`tools/r_oracle/known_scale_gaussian_dep_residuals` check the
public R and Julia outputs. The parity guide and the known-SD
Gaussian decision note describe the estimand and row filtering.

## 5. Checks Run

All 158 focused checks, 303 prediction checks and 305 fit checks
passed. Seven pinned R tables match the naming candidate byte
for byte. The tiny-SD check uses a separate high-precision answer.

The clean R and Julia guide sessions matched 320 ordered rows.
The largest residual difference was 3.62e-06.

The audit verified 39 rendered Julia pages, 25 audited navigation
targets, the data download and both exact residual examples. The
existing R candidate passed its 369-page audit.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The shuffled long rows exercise the retained input permutation.
The response filter includes one known and one unknown name.
The tail fixture reaches both CDF clips and keeps finite normal
scores. The near-collinear tiny-SD fixture compares Julia with a
256-bit covariance solve. Both R inventory deletion controls passed.

## 7a. Issue Ledger

One scoped case records the known-SD exact residual method.
The ledger has 973 scoped cases on 185 of 284 pinned keys.
Simulation ranks remain separate.

## 8. Consistency Audit

The two R builds agree on all report columns and values. The
existing fitting and prediction checks also pass. The independent
review checked the stabilized formula, argument aliases, input row
mapping and seed behavior.

## 9. What Did Not Go Smoothly

The lower raw tail probability was positive even though it was
smaller than machine epsilon. The fixture now checks that raw
probability separately from the clipped probability. The stable
tiny-SD calculation has independent numerical evidence.

## 10. Known Residuals

The exact residual route covers complete known-SD Gaussian fits.
Simulation ranks, plot rendering for this method, fit-health
reporting, and the omitted-scale model remain open. The paired R
checks cover ordinary observation SDs, including an active
covariance floor. The full acceptance and Julia suite gates remain open.

## 11. Team Learning

Keep the raw CDF bounds when clipping for a report. The same tail
may have a small positive probability before the clip and the same
finite normal residual as a zero probability after the clip.
Repeated observation labels need the original row map.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: both layouts, both scales, original row numbers,
response selection, preserved RNG and clipped tails.

## 12. Cross-Product Coverage

The paired report covers Gaussian response intercepts, complete
wide and long data, and a known positive observation SD.

Does NOT cover weighted or incomplete training data, inferred
observation SD, paired modes of simulation, or plotting.
