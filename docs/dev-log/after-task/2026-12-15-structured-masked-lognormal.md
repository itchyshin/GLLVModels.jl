# Structured rank selection for masked Lognormal responses

## 1. Goal

Compare ranks for named covariance sources using measured Lognormal responses,
including prediction for held groups of replicated measurements.

## 2. Implemented

`select_lv` accepts a Boolean mask or derives one from `missing`. Only measured
finite positive values enter the log transformation. A candidate's likelihood
and information criteria include the Jacobian for those cells. Blocked selection
requires `site_groups` and uses measured training responses to estimate the mean,
source trait covariances and residual SD. The held score uses the training estimates,
the joint and training Gaussian likelihoods and the Jacobian for the measured
held cells. Fold records include measured cell and group counts. An incomplete
blocked comparison withholds a winner. The full-data refit returns a
`LognormalSourcesFit`.

## 3a. Decisions and Rejected Alternatives

The masked route uses the observed-cell Gaussian likelihood and its design and
residual-alias checks. It uses the existing `g_tol` and finite positive residual
variance check. The default blocked fit retries a nonconverged masked Gaussian
optimizer with BFGS from training data only. An explicit optimizer controls both
training and refitting. The all-measured case uses the complete-data method.
No additional assumptions affect the likelihood or eligibility rules.

## 4. Files Touched

- `src/structured_rank_selection.jl`
- `test/auto/test_lognormal_rank_sources.jl`
- `README.md`
- `docs/src/rank-selection.md`
- `docs/dev-log/check-log.md`
- `docs/dev-log/after-task/2026-12-15-structured-masked-lognormal.md`

## 5. Checks Run

`python3 tools/check_reader_surface.py --landing-contract` passed across 24
source files. On Julia 1.13.4 with one Julia and BLAS thread, the focused
Lognormal, masked Gaussian, structured selector and shortcut suites passed
245 assertions in 134.67 seconds. The two-rank tutorial ran through IC and CV
with 92 measured cells and 69 training and 23 held cells per fold.

At all 16 fitted R BFGS parameter points, the Julia scorer matched the native
training and held likelihoods within `4.82e-11` and `5.55e-13` respectively.
A NumPy Schur-complement calculation matched within `4.81e-11` and `4.84e-13`.

Four separate public selector calls on Totoro, one per rank pair, scored all
16 folds with the default Julia optimizer. Every split had 294 measured
training cells and 98 measured held cells, across 30 and 10 groups.
Recombining the saved fold losses selected (1,1). The losses at (0,1), (0,2),
(1,1), and (1,2) were 380.26842, 360.04762, 354.24334, and 361.57883.
The (1,1) single-pair call refit on 392 cells with 26 parameters, a log
likelihood of −341.52689948, and an outer gradient of `5.09e-7`. The largest
held-score difference against the independently fitted R BFGS grid was
0.14868 at (1,2), fold 2. The Julia replay of that training fold qualified
in 119 optimizer iterations with gradient `6.78e-7`. Its training log
likelihood was −257.33261, compared with −257.29993 for R BFGS. The fitted
residual SDs were 0.37532 and 0.37393 respectively.

All four single-pair information-criterion fits qualified on 392 measured
cells. AIC and site BIC selected (1,1), with scores 735.05380 and
778.96466. Cell BIC selected (0,2), with score 836.91279. These are the same
rank choices as R BFGS. The largest fitted log likelihood difference was
0.06766 at (0,2). The four workers completed CV and IC in 517 to 950
seconds each, with one Julia and BLAS thread per worker. The runs used the
same pinned Manifest and Julia 1.13.4 as the local run.

## 6. Tests of the Tests

The test likelihood is computed from the observed submatrix of the full
covariance. The fold check conditions the same covariance via a Schur
complement, then adds the original-scale density term. Altering measured held
responses tests that the comparison uses the same training fit. The separate
hidden-value case gives masked cells zero, negative and nonfinite data.

## 7a. Issue Ledger

G8b of the structured-rank follow-up introduces masked Lognormal selection.
The ordinary CV work in #1722 has independent source and tests.

## 8. Consistency Audit

The Gaussian and complete Lognormal tests cover the selection paths adjacent
to this change. The tutorial uses the same public selector and fold checks.
The group-count rule requires observations in a group before the group
contributes to the fold metadata or site BIC. The coordinator reviewed the
score algebra, metadata flow, mask and grouping rules, and reuse of the
observed-cell residual alias check.

## 9. What Did Not Go Smoothly

The first local fixture script finished the selector call after about
20 minutes, then checked 15 training and 5 held groups before saving its
output. It stopped at that check. The fixture has 40 groups, so the expected
counts are 30 and 10. The shared-server rerun writes the rank and fold rows
before checking them.

## 10. Known Residuals

The fixture is a single simulated replicated dataset with fixed kernels.
Inference for source covariances, varying sampling patterns and general
out-of-sample prediction remain outside this evaluation. The grouped fixture
comparison combined saved single-pair calls. Exact shortcut delegation was
checked on the smaller regression fixture. The full package suites and
Documenter site build remain unverified in this slice.

## 11. Team Learning

Record convergence and parameter-point score agreement separately. Two fits
can supply different predictive scores if the optimizers reach different
training estimates. The observed-cell check and the existing strict
convergence decision guided this change. The Golden Set was not run for this
isolated selector change.

## 12. Cross-Product Coverage

The route covers masked structured Lognormal AIC, cell and site BIC, whole-group
blocked CV, and the structured `fit_gllvm` shortcut. It does NOT cover ordinary
single-term CV, interval estimates, new-data prediction or fitting the
observation process.
