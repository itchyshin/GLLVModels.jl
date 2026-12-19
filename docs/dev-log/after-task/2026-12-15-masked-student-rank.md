# G23b measured Student-t structured ranks

## 1. Goal

Fit and compare structured covariance-source ranks for measured Student-t trait responses, with fixed or estimated degrees of freedom.

## 2. Implemented

The structured selector accepts a Boolean mask or missing Student-t responses for information criteria and whole-group cross-validation. The rank shortcut uses the same selector. The Student-t kernel gathers per-trait scales and degrees of freedom for the measured cells and sums their likelihood gradients by trait. Starting values use measured trait medians, replicate differences and pairs of measurements.

## 3a. Decisions and Rejected Alternatives

The fit and held score both use signed observed conditional curvature. A bounded trial that finds a higher conditional log joint invalidates the held score. The score uses the training estimates in both terms of the likelihood difference. Each trait's covariance moments use products of its measured values with the other trait's measured values. No unmeasured response value enters a starting point. Assumptions made without asking are none.

## 4. Files Touched

- `README.md`
- `src/poisson_rank_sources.jl`
- `src/structured_rank_selection.jl`
- `test/auto/test_structured_student_rank.jl`
- `docs/make.jl`
- `docs/src/rank-selection.md`
- `docs/src/assets/structured-rank-student-kernel.csv`
- `docs/src/assets/structured-rank-student-responses.csv`
- `docs/dev-log/check-log.md`
- `docs/dev-log/after-task/2026-12-15-masked-student-rank.md`

## 5. Checks Run

Julia 1.13.4 and Optim 1.13.3 ran locally with one Julia and one BLAS thread. The Student-t test file passed 333 assertions. The neighboring zero-truncated NB2, masked zero-truncated count, masked mixed and rank shortcut files passed 245 assertions. Both df modes fitted four BIC candidates on 568 measured responses and scored 16 folds with 426 measured training and 142 measured held responses apiece. Both BIC and CV chose `(phy=0, tip=0)` in each df mode, and both CV winners refitted. The shortcuts reproduced all tables and returned fits exactly. A held-only perturbation retained identical training parameters and likelihood. It changed the fixed-df score from −160.6143039917431 to −161.94296527975087 and the estimated-df score from −163.31986741135597 to −165.42659681504642. Native training endpoint exports reproduced the selector scores exactly.

The follow-up reader change copies `structured-rank-*.csv` to the `assets/` directory of each rendered site. The full local Documenter build exited successfully before the last tutorial prose update. VitePress rendered the final tutorial from the updated generated Markdown. The exact postbuild code passed eight checks on local and synthetic deployment output directories. The reader check passed for 38 rendered pages. All 19 rendered rank CSVs matched their source bytes, and all four CSV links in the rank tutorial resolved, including both ordinal and Student-t fixtures.

## 6. Tests of the Tests

The measured-fold regression failed on the parent commit at the old complete-response gate. Finite differences cover all mean, covariance, log-scale and estimated log-df coordinates with and without compression of the covariance-source span. The tests change omitted cells to nonfinite values, reject unobservable and constant training traits, verify counts when an entire group is unmeasured, accept a positive held log density, and reject a demonstrated rival mode. A comparison with archived parent `decfe8def` gave identical text output for complete-data starts, objectives, gradients, fitted parameters and optimizer diagnostics in both df modes.

## 7a. Issue Ledger

G23b Julia implementation is local. The programme lane owns the cross-engine comparison and capability disposition.

## 8. Consistency Audit

The shared fitting and scoring paths agree at each training endpoint on the measured grid. The local reader source check passed for 24 files. The response and kernel CSV hashes match the coevolution fixture manifest. The literal estimated-df tutorial ran from those assets and returned the same BIC and CV choices as the full fitted grid.

Tutorial prose assessment, self-review on 2026-12-15. Style 2/10 with medium confidence for the short measured Student-t section. The measured training and held counts give readers a direct check on the fold setup. The score paragraph explains the two likelihoods and the rule for a failed fold. Science passes within the conditional Laplace workflow. Facts pass against the checked input and fitted grid. References are inapplicable because the section links only to its input files.

## 9. What Did Not Go Smoothly

The dedicated environment was needed because the worktree has no manifest. The outset regression confirmed that the old selector stopped at the complete-data check. The after-task structure check passed. The aggregate closeout compiler checked the vault's separate book-format, brain-campaign and brain-visuals ledgers, which have unmet gates. The repository-level aggregate check found a malformed entry in the separate `.unlazy/totoro-t4-p6-grid/GATES.md` ledger.

The first rendered link check found that VitePress had emitted Student-t and ordinal CSV links without copying the files. The postbuild copy repaired the links and preserves the existing local version-picker behavior.

## 10. Known Residuals

The package-wide test suite and formal pre-publish review remain pending. Independently optimized cross-engine endpoints and scientific calibration are separate acceptance checks.

## 11. Team Learning

Retain one trait index per measured cell through source factorization and prediction. Compute the Student-t normalizer derivative once per trait, then index it with that same mapping. A continuous held score can be positive.

Memory receipt: The GLLVM.jl route, scoped lease and validation harness led the work.

Golden Set: The existing complete-data Student-t tests and signed-curvature and rival-mode controls were exercised.

## 12. Cross-Product Coverage

This covers Julia measured-cell structured Student-t information criteria, whole-group CV and the rank shortcut for fixed or estimated degrees of freedom. This does NOT cover model calibration, package-wide Student-t missing-data behavior or downstream uncertainty after rank selection.
