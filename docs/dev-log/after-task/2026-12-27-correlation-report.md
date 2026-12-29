# Gaussian correlation tables and fixed-kernel reports

## 1. Goal

Match the checked R correlation table on ordinary Julia Gaussian
fits and verify the public fixed-kernel separability report.

## 2. Implemented

Use `extract_correlations(fit; format = :r_table)` on the checked wide
and grouped fits. The table retains response order, tier and interval
status. The paired examples show wide and long formulas for the same
Gaussian data. The fixed-kernel example checks the report before fitting.

## 3a. Decisions and Rejected Alternatives

The format option requests the table. Interval method is a separate
option. The pinned Fisher interval is heuristic, and its default sample
size counts fitted incidence levels within each tier. The replicated
fixture has 144 within-unit record groups over 288 measurement rows.

## 4. Files Touched

`src/r_api_correlations.jl` implements the report and
`src/r_api_extractors.jl` loads it. The parity guide and case ledger
record the paired checks. Four runners in `tools/r_oracle/` cover
the correlation and fixed-kernel reports.

## 5. Checks Run

The public correlation fixtures passed 461 checks. Fixed-kernel
separability passed 16 paired checks. Pinned and naming-candidate
R outputs match byte for byte. The two exact guides ran in clean
sessions with R absent from the Julia PATH. Six correlation points
and one Fisher interval agreed within 1.13e-6. The fixed-kernel
example gives the same similarity of 0.8 and high-overlap verdict.

The Julia site rendered 39 pages and passed 25 navigation checks.
Both guides and their downloadable data rendered. The unchanged
369-page local R naming candidate passed its existing audit.

R oracle `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The correlation fixtures check covariance by fitted tier, pair labels,
Fisher sample sizes and interval eligibility. The fixed-kernel fixture
reorders named levels and tests an exact threshold, a diagonal-only
kernel and invalid inputs.

## 7a. Issue Ledger

Three scoped cases cover two additional keys. The ledger has 954 cases
over 180 of 284 keys. Both deletion controls passed. There are 104 keys
without a scoped case, including two with accepted visibility differences.

## 8. Consistency Audit

The existing 185 extractor and 107 kernel-separability checks passed.
The matrix methods owned by closing-run #2081 and the covariance
aliases owned by #2234 were excluded from this patch.

## 9. What Did Not Go Smoothly

The first rank-one check produced an interval for a correlation that
had rounded inside the open interval from -1 to 1. The report now
computes the exact product of loading signs on the loading-only route.
The first implementation also overlapped #2081. Its native method
edits were restored after checking the complete draft diff.

## 10. Known Residuals

Profile and bootstrap intervals are outside this tranche. Other fit
classes and full Julia suites remain open. The next pinned pilot
confirmed the variance decomposition of `getREsd` for an integrated
Gaussian model. An independent replay of the pinned marginal Hessian
and both conditional variance terms reproduced its reported SDs within
3.51e-12 at the R solution. Julia implementation is pending.

## 11. Team Learning

An independently fitted covariance can match while an interval's
eligibility differs at a rank boundary. Check the reported status and
the fitted incidence counts separately from the numeric correlations.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: wide, long, two tiers, finite and boundary Fisher intervals,
reordered kernel names and exact threshold.

## 12. Cross-Product Coverage

This tranche covers the checked wide and grouped Gaussian point and
Fisher correlation reports and fixed-kernel diagnostics.

`does NOT cover`

Other correlation classes, profile intervals, bootstrap intervals,
new covariance aliases or random-effect uncertainty.
