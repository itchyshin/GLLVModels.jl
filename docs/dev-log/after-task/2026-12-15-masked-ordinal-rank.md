# G22b measured ordinal structured ranks

## 1. Goal

Fit and compare cumulative logit and probit rank candidates on measured ordinal cells in the structured covariance-source selector.

## 2. Implemented

`select_lv` fits information-criterion candidates and whole-group cross-validation folds with a Boolean mask or missing responses. Fold counts identify how many measured cells and groups contribute to training and scoring. The existing `fit_gllvm` shortcut returns the selected fit. The reader example uses the shared simulated response and kernel files.

## 3a. Decisions and Rejected Alternatives

Keep the source projections and put a zero log-likelihood contribution and zero derivatives at every unmeasured cell. Keep the original measured codes and estimate cutpoints within training. An unsupported held category gives an unavailable score under the existing incomplete-grid rule. Implicit recoding would change which cutpoint a category uses. Assumptions made without asking are none.

## 4. Files Touched

- `src/structured_ordinal_rank.jl`
- `src/structured_rank_selection.jl`
- `test/auto/test_structured_ordinal_rank.jl`
- `docs/src/rank-selection.md`
- `docs/src/assets/structured-rank-ordinal-responses.csv`
- `docs/src/assets/structured-rank-ordinal-kernel.csv`
- `docs/dev-log/check-log.md`
- `docs/dev-log/after-task/2026-12-15-masked-ordinal-rank.md`

## 5. Checks Run

Julia 1.13.4 with one Julia and one BLAS thread passed 255 assertions in `test/auto/test_structured_ordinal_rank.jl`. The tests include finite differences for the masked objective, both links, frozen complete-data points, actual masked fits, sample counts, and selection and shortcut checks. On both links, a held category change moved the score and kept the training parameters, cutpoints and log likelihood exactly equal.

Both code blocks extracted from the ordinal tutorial ran in one session. All four logit BIC fits used 568 measured cells, and all 16 logit fold scores used 426 training and 142 held cells from 18 and six groups, respectively. The tutorial chose `(phy=0, tip=0)` by BIC and `(phy=1, tip=0)` by blocked CV and returned a full-data refit. The tutorial assets matched the shared coevolution fixture SHA-256 hashes. The reader source check passed for 24 files. `git diff --check` passed.

## 6. Tests of the Tests

The invalid placeholders exercise both mask encodings and would fail if masked values were read as codes. A held-only category, an empty held fold, and an empty training fold exercise the public failure paths. Finite differences exercise the intercept, covariance and cutpoint gradients when two cells have no contribution.

## 7a. Issue Ledger

G22b Julia implementation and local workflow pass. The parent lane owns the paired fitted comparison.

## 8. Consistency Audit

The complete ordinal fixtures and fixed-point held-score comparisons still pass. The masked diagnostics use the count names shared by other structured selectors. The public shortcut is exercised through the structured source overload.

Tutorial style assessment 2/10, medium confidence on the short ordinal section. Naming the exact cells and held groups after showing the code gives readers a result to check. Science passes within the conditional Laplace scoring workflow. Facts pass against the exact runnable tutorial and copied fixture. References are inapplicable because this section cites only its input data. Self-review on 2026-12-15.

## 9. What Did Not Go Smoothly

The original suite expected missing values to be rejected. The assertions now check measured counts and retention of unavailable scores. The fixture check caught an incorrect assumed category count for the third response before the fitted run.

The after-task report passed the structure check. The aggregate closeout validator found a malformed gate in the existing `.unlazy/totoro-t4-p6-grid/GATES.md` ledger for a separate task.

## 10. Known Residuals

The package-wide suite and rendered Documenter build were outside this local check. The parent lane owns the independent fitted R and Julia comparison.

## 11. Team Learning

Apply the mask before computing empirical category frequencies. A held score must also use the same training cutpoints in both terms of the likelihood difference.

Memory receipt: The Julia route, validation harness, and scoped lane ownership guided the local work.

Golden Set: The existing complete-data ordinal fixed-point suite and the nearby missing-mask failure controls were exercised.

## 12. Cross-Product Coverage

This covers structured intercept-only ordinal information criteria, whole-group CV, and the fitted shortcut for cumulative logit and probit with missing entries or a Boolean observation mask. This check does NOT cover calibration, a new ordinal model, or the paired fit receipt.
