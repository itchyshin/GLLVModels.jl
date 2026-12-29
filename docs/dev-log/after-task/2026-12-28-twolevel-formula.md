# Replicated Gaussian formulas on the ordinary Julia API

## 1. Goal

Fit a replicated Gaussian model through the same public workflow
in wide and long data. Compare the two covariance tiers, fitted
means, and input keys with pinned gllvmTMB.

## 2. Implemented

Ordinary `gllvm` accepts one latent term per grouping column,
`unit` and `unit_obs`, for complete replicated Gaussian data.
The fit stores each record's parent unit and returns predictions
in input order. Existing covariance extractors report the
between-unit and within-unit components.

## 3a. Decisions and Rejected Alternatives

With the observation SD omitted, the Julia formula reports the
combined within-unit covariance. A supplied positive SD separates
known observation error from that covariance. When the floor
binds, the likelihood is refitted with the known variance fixed.
Explicit zero is reserved for the exact-kernel route in pinned R,
and the ordinary replicated formula refuses it.

## 4. Files Touched

The quoted formula entry point, the Gaussian two-level optimizer,
paired and native checks, the parity guide, downloadable data,
post-fit reference, and the acceptance ledger.

## 5. Checks Run

The 252 paired checks cover balanced and unbalanced replication,
a binding observation SD, and both layouts on the pinned and
naming-candidate R builds. The clean tutorial passed 12 checks.
The 163 native and neighboring checks passed. The local Julia
render checked 39 pages, 25 navigation targets, and the two
replicated formulas and download. The existing 369-page R
site passed its audit.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

Reverse the input rows and check that record keys and predictions
reverse together. Remove four records from different groups to
vary replication. Set the known SD to 0.6 and confirm that the
unconstrained fit would put unique variance below the known
variance. Recompute the profiled likelihood from dense Gaussian
covariance matrices at both engines' fitted points.

## 7a. Issue Ledger

Five cases bring the ledger to 1017 cases across 195 of 284 pinned
keys. The two inventory deletion controls passed. The installed
R package matched 297 pinned files and its archived shared library.

## 8. Consistency Audit

The wide and long examples use the same measurements and tiers.
Predictions carry the record key in addition to unit and response.
Relative to the older covariance-only check, the documented
workflow now starts at `gllvm` in both Julia examples.

## 9. What Did Not Go Smoothly

Eight initial comparisons failed the 2e-6 threshold for unbalanced
between-unit covariance or correlation. Tighter R controls gave
the same fit. The independent dense check verified both fitted
likelihoods, which differ by 1.78e-8. The unbalanced between-unit
check now uses a documented 2e-5 threshold. The balanced covariance
and prediction checks retain their original thresholds. The first
rendered-page check expected the wrong record selector. Correcting
the check to expect `unit_obs = :unit_obs` cleared the rendered audit.

## 10. Known Residuals

The formula accepts complete response vectors with one cell per
response and record. Retained or duplicate measurements, known
structured tiers, covariates, and inferential or diagnostic reports
remain outside the checked route. The package-wide suite and the
full parity goal remain open. Independent static review found
no blockers for the checked replicated Gaussian route.

## 11. Team Learning

A known observation variance can bind even when the combined
within-unit covariance is positive definite. Adding it inside the
likelihood preserves the required lower bound on each unique
variance. On the binding fixture, both engines agree within 5.2e-8
in log likelihood. Compare the covariance and fitted objective
at their own coordinates before attributing small estimate gaps.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: balanced and unequal replication, both layouts, and
a known observation SD at a binding floor.

## 12. Cross-Product Coverage

Complete Gaussian response vectors, one rank-one latent term per
tier, balanced and unbalanced replication, fitted and fixed
training predictions, and both covariance reports.

Open checks include repeated measurements within a response-record
cell, retained missing responses, structured tiers, covariates, and
inference and diagnostics.
<!-- check-after-task.R scope marker: does NOT cover -->
