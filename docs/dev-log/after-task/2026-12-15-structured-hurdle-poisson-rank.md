# After Task | Structured hurdle Poisson ranks

## 1. Goal

Compare covariance-source ranks for the positive-count part of a hurdle
Poisson model. The named Julia selector and selected-fit shortcut use
whole-group CV or information criteria on the measured outcomes.

## 2. Implemented

Each trait has its own occurrence intercept. The count model estimates
its own intercept and uses the existing masked zero-truncated Poisson
Laplace fit for the named sources. The result retains both the
positive-count fit and occurrence logits. The hurdle likelihood and
degrees of freedom include both components. The sample size counts each
measured cell, including measured zeros.

The blocked score adds the held occurrence log mass to the change in
the count Laplace log likelihood from adding the held positive counts.
Both likelihood terms use parameters estimated from the training
groups. A held fold of measured zeros has an exactly zero contribution
from the count component.

## 3a. Decisions and Rejected Alternatives

Use the audited intercept-only occurrence model. Estimating the
occurrence logits from measured zeros and positives gives the
closed-form Bernoulli likelihood maximum. Reuse the native truncated
count fit and its common-coordinate training likelihood check. The
existing rank selectors handle candidate status and ties and use the
hurdle model's measured-cell and group counts for their penalties.

## 4. Files Touched

- `src/structured_rank_selection.jl` and
  `src/structured_hurdle_poisson_rank.jl`
- `test/auto/test_structured_hurdle_poisson_rank.jl`
- `README.md`, `docs/src/rank-selection.md`,
  `docs/dev-log/check-log.md` and this report

## 5. Checks Run

Julia 1.13.4 and BLAS each used one thread. The focused test run
passed 424 assertions, including 27 on the new public route, the
standalone hurdle fit, the masked truncated count selector and
the no-Gaussian mixed selector. The reader-source check passed for
24 files.

The rank-zero public pilot qualified one IC candidate and all four
held folds. Its likelihood was `-594.1499279448233` and cell BIC was
`1307.7250926854558`. The pilot used 20 fixed parameters, 392 measured
cells and 219 positive counts. With 294 training and 98 held
measurements per fold, its held scores matched the archived Julia
component pilot within `4.55e-13` log units. The cell BIC difference
was `4.09e-12`. Public selector calls took 22 and 26 seconds after
compilation began. The measured grid had a planned 3–8 minute
runtime and a 12-minute cap.

All four measured IC candidates and 16 held folds qualified. The
candidate parameter counts were 25, 29, 30 and 34 at ranks
`(0,1)`, `(0,2)`, `(1,1)` and `(1,2)`, respectively. Both cell BIC
and blocked CV selected `(0,1)`. The two automatic shortcuts
returned the same candidate results and fits as the explicit
selector. The measured logs contain zero warnings.

Independent Python replay matched the four IC likelihoods within
`9.09e-13` log units and the 16 combined training and held scores
within `4.55e-13`. Across the separately recorded occurrence and
count values, the largest gap was `5.40e-13`. At ranks `(0,1)` in
fold 1, changing a held positive count from three to five changed
its held score by `-1.30809932231`. Changing a held zero to two
changed the score by `-1.06478311526`. Both perturbations kept the
training estimates and likelihood exactly equal. The independent
held changes agreed within `5.69e-14` log units.

The numerical receipts are under
`~/local-scratch/lanes/rank-preview-hurdle-poisson-julia/`.

## 6. Tests of the Tests

At `1b3da9645`, the new public test failed at family dispatch before
fitting. The staged tests check the measured BIC basis, count subfit,
masking and the implicit training occurrence model. A held fold composed
entirely of zeros reproduces its Bernoulli log mass. A fold whose
training data contain only positive outcomes for one trait records the
support failure and withholds the winner.

The fitted replay also rejects the count-only likelihood, the
positive-count sample size in place of the measured sample size,
altered occurrence logits, and a wrong held score.

## 7a. Issue Ledger

Coevolution G29a records the audited fixed-coordinate alignment and
G29b records the native component pilots. The subsequent gate pairs
the public Julia and R fits and their independent fitted replays.

## 8. Consistency Audit

The measured fixture combines the archived Bernoulli and truncated
Poisson columns at their original trait positions. The group kernels,
folds and eight omitted cells match the fixed evidence. Occurrence
uses all measured outcomes. For the count training fit and
common-coordinate evaluations, the mask includes only measured
positive counts. The conditional count component has the same
normalizer, observed curvature and source parameterization as the
existing masked truncated Poisson workflow.

## 9. What Did Not Go Smoothly

The inherited named selector refused a masked `HurdlePoisson()`.
The inherited count CV also requires held count data. The new
hurdle scorer evaluates an identical training and joint count
likelihood for an all-zero held block.

## 10. Known Residuals

The named hurdle interface supplies rank comparison and point estimates.
Prediction, post-selection intervals, and the full package suite
remain separate work. The report structure check passed. The
repository-wide closeout encountered the pre-existing malformed
gate in `.unlazy/totoro-t4-p6-grid/GATES.md`.

## 11. Team Learning

The audited component factorization identifies the fit, the
measurement basis for BIC, and the correct held score. Keep the
observed-outcome mask and positive-count mask distinct across fitting,
scoring, and reporting.

Golden Set uses the archived five-trait measured hurdle fixture and
the supported zero-only held case.

## 12. Cross-Product Coverage

Covers intercept-only occurrence and covariance ranks on the
positive-count predictor in the checked named Julia workflow.

This slice does NOT cover covariate-dependent occurrence, shared
occurrence/count fields, mixed-family hurdle traits, or other hurdle
response laws.
