# GLLVM package sweep and local parity repairs

## 1. Goal

Run the package checks on the ordinary Julia parity candidate and resolve
failures introduced by the public API and its documentation. Record the
remaining numerical failures and ownership limits.

## 2. Implemented

The post-fit help now describes the accepted prediction, simulation and
residual keywords. The signature test handles union dispatch and checks
the concrete methods that support masks or offsets. Predictive checks use
the same Float64 accumulation for the built-in standard deviation on
packed and strided rows of the checked response matrices.

The replay regression distinguishes an unnamed override from a fit
without a saved replay call. The temporal check now verifies that the data
precede the ordinary long and wide fit calls in the same example. The
COM-Poisson rank tests and guide cover blocked CV with two distinct fixed
kernels on one grouping, including fit failure and crossed-group refusal.

The R bridge help identifies `gllvm_julia_setup()` as the R-side startup
and uses `using GLLVModels` in an existing Julia session.

## 3a. Decisions and Rejected Alternatives

Keep native defaults and existing numeric tolerances. Preserve the
original replay fixture and check the more specific refusal messages
separately. The rank-zero matrix ridge error is already implemented
in draft #2282. The parity lane keeps the independently verified
restoration in scratch while that draft owns the same hunk.

## 4. Files Touched

The first repair batch updated post-fit docstrings, the Float32 statistic
path in `src/diagnostics.jl`, reference links, the news fragment and
the source-frame test filename. The second updated the replay and
COM-Poisson tests, the temporal snippet check and the rank guide. The
pinned R JuliaCall setup probe and the parity ledger record the approved
startup exception.

## 5. Checks Run

Four `Pkg.test()` shards ran on Julia 1.13.5 on the Mac with one Julia
thread and one BLAS thread each. Across the original frozen candidate,
335,475 assertions passed, 95 failed, one errored and 100 were marked
broken. The package source and test manifest verifies 1,695 files.

The first live repair gate passed 5,903 assertions. Replaying the eight
remaining numerical assertions with the exact Julia starting code
reproduced all eight failures. The Group 2 baseline passed 346 other
assertions, and Group 4 passed 149. Logs are in
`../gllvm-runtime/package-numerical-baseline-1228/`.

The second live repair gate passed 100 assertions in 3 minutes.
It includes the replay and temporal files and the COM-Poisson subset
of the boundary matrix. The existing paired Julia replay passed 68
checks against the retained pinned R tables.

The genuine pinned R startup probe verifies the loaded package path,
project restoration and repeated setup. The R site still has 369 pages
and all 382 checked source inputs match the current R naming candidate.

The strict local Documenter build exited zero. It passed 39 rendered
pages, 25 navigation routes and the startup and rank-guide checks. All
675 files in the Julia site manifest matched after the build.

## 6. Tests of the Tests

The Float32 regression fails 12 observed standard deviations on the
starting implementation. All 30 exact p-value comparisons pass there.
The repair passes all 60 comparisons. A separate no-fit probe covers
custom statistic callbacks, large integers, missing values and empty masks.
The checks recognize a temporal snippet with its data definition removed
or moved after the call. The COM-Poisson regression independently checks
fold identities and row counts before testing an incomplete fit.

## 7a. Issue Ledger

The pinned export and S3 key checks passed, including both deletion
controls. The ledger has 1,225 scoped cases on 273 of 284 keys. The R
oracle remains `217a2e6b3408e050da44018af4387ef4a8a3dc96`. The Julia
candidate is based on `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
The R-only startup exception is in local vault commit `a2b59e33`.
The `spde` entry records the existing #1673 visibility approval.
The legacy formula difference remains open.

## 8. Consistency Audit

The method-signature check covers analyzed help entries and concrete
native dispatch separately. The second sweep retains the P1 R replay
fixture and the existing native Julia error for an unnamed override.
Renaming the source-frame test keeps it in the same test group and
updates all three ledger references. Independent review found no blocker
in the focused repairs and distinguished direct matrix statistics from
paired formula fits.

## 9. What Did Not Go Smoothly

A serial run of `Pkg.test()` was stopped after 21 minutes when the
repository's timing records showed that it would exceed the three-hour
budget. The existing four-way test split finished within about 100 minutes.
Several failures were stale assumptions in tests. The independent
Julia baseline replay separates eight numerical failures from the repairs.

## 10. Known Residuals

The full package gate is open. Eight numerical assertions still fail
on the starting Julia code and the parity candidate. The matrix ridge
error is pending in #2282. The #2185 ridge report and the #2190 figure
options have separate ownership decisions. #2110 stays held under D-394.
The all-zero Poisson profile refusal remains in scratch pending a decision.

Pinned R's checked pure-diagonal Gaussian slope model fits through
deprecated `unique()` and returns three SD or variance rows. The two
modern formula spellings tested either refuse augmented slopes or require
positive rank. This leaves `slope_sd_ci` and its print method open. Their
implementation overlaps draft #2065.

## 11. Team Learning

Run the exact baseline before changing a numeric regression expectation.
Check captured model behavior, documentation and test preconditions
separately. Keep generated evidence tied to its source hashes so an
unchanged R site and independent fixture can be reused.

Memory receipt: D-392 and local vault commit `a2b59e33`.
Golden Set: the 60 Float32 assertions, three post-fit keyword generics,
four temporal replay outcomes, two-kernel blocked CV, and pinned startup.

## 12. Cross-Product Coverage

The label `does NOT cover` applies to untested post-fit classes, full
package readiness, and DRM contracts.
