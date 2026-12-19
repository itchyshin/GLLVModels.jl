# After Task | Measured Tweedie ranks

## 1. Goal

Compare structured Tweedie ranks with a fixed common power or an
estimated power for each response. Fit whole-group CV candidates
on measured training cells and score them on measured held cells.

## 2. Implemented

The selector and fitted shortcut accept a Boolean mask or missing
measurements. A measured zero contributes its Tweedie probability mass.
Each measured cell indexes its own response mean, dispersion and power.
The model projects the covariance derivative back to the full group
source coordinates and sums the mean, dispersion and power derivatives
by response. Cell BIC and site BIC count the measured cells and groups.

Each training split needs replicated measured groups and at least
two distinct positive measurements for every response. The fold
table keeps measured cell, group and zero counts. A failed required
fold withholds rank selection and the shortcut's refit.

## 3a. Decisions and Rejected Alternatives

The partial-data likelihood uses the existing Tweedie normalizer,
Laplace determinant and numerical admission checks. It uses measured
rows of the original group covariance lift. The measured linear
predictor start uses a log offset from the positive measured responses.
If a group lacks measurements for one response, the starting
loading calculation uses that response's overall measured working mean.
The Delta and Tweedie paths share this group summary and the count logic.

## 4. Files Touched

- `src/structured_tweedie_rank.jl`
- `src/structured_delta_rank.jl`
- `src/structured_rank_selection.jl`
- `test/auto/test_structured_tweedie_rank.jl`
- `docs/src/rank-selection.md`
- `docs/dev-log/check-log.md`
- `docs/dev-log/after-task/2026-12-15-masked-tweedie-rank.md`

## 5. Checks Run

Julia 1.13.4 with one Julia and one BLAS thread ran the Tweedie and
Delta structured-rank files using `--project=. --startup-file=no`.
All 206 Tweedie assertions (48.65 s) and 210 Delta assertions (14.62 s)
passed. Timings are elapsed by file and include compilation. The
reader source check passed for 24 files, and `git diff --check` passed.

The extracted tutorial ran eight masked BIC candidates in 17.56 s.
Every candidate was eligible and used 424 measured cells. Both power
modes selected `(phy = 0, tip = 0)` by cell BIC. Each interleaved fold
had 318 training and 106 held cells, including 49 to 50 training zeros
and 16 to 17 held zeros. A supplied missing-score row checked the
fold-table expression.

## 6. Tests of the Tests

Both power specifications check every analytic ragged-cell gradient
coordinate with central differences and reproduce the native
likelihood on an independently constructed measured covariance
factor. Masked invalid placeholders and missing responses give
identical estimated parameters. Increasing a measured held amount
changes the held score with identical training parameters and training
likelihood. Training with one measured positive amount in one trait
fails even when additional positive values appear in the omitted
cells. A fully unmeasured held fold also withholds selection.

## 7a. Issue Ledger

This is the Julia implementation component of G20b. The coordinating
lane owns the paired fitted receipts and replay of saved training
points. G20a supplies the common-parameter check for both power modes.

## 8. Consistency Audit

The focused Tweedie file includes complete-data reference likelihoods,
the rank-zero parameter counts, interior-power checks and positive held
log density. The adjacent Delta file exercises the shared group and
fold helpers on both of its measured and complete likelihoods.
The tutorial and archived fixture have the same response and kernel
checksums.

## 9. What Did Not Go Smoothly

The report passed the structure check. The acceptance-ledger check
stopped at the existing `.unlazy/totoro-t4-p6-grid/GATES.md`, where
a gate lacks an explicit ID.

## 10. Known Residuals

The full package suite and rendered Documenter build remain pending.
The paired optimization comparison and independent review are separate
from the focused checks on this branch.

## 11. Team Learning

The compound Poisson point mass at a measured zero uses the same
power as the corresponding positive amount density. The fitted shortcut
inherits the mask, training support checks and availability of the
selected rank from the selector.

Memory receipt: Julia routing and the validation harness informed the
focused one-core evidence ladder. Golden Set: the complete numerical
derivative, support and positive-density controls ran with the
measured-response regressions.

## 12. Cross-Product Coverage

This checkpoint covers measured intercept-only Tweedie information
criteria, whole-group CV and the fitted shortcut for both power modes
on the replicated two-source geometry. It does NOT cover other
geometries, covariate models, approximation error relative to the exact
marginal likelihood, selection calibration or release validation.
