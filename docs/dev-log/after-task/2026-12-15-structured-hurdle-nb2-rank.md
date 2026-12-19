# After Task | Structured hurdle NB2 ranks

## 1. Goal

Compare named covariance ranks for the positive-count component of a
hurdle NB2 model in Julia. Estimate one occurrence intercept and one
conditional size per trait. Use information criteria or training-only
whole-group CV on the measured outcomes.

## 2. Implemented

The named `select_lv` and `fit_gllvm` routes accept `HurdleNB()`.
The occurrence likelihood uses each measured zero or positive outcome.
The count likelihood uses measured positive counts with the native
zero-truncated NB2 fitter and its signed observed curvature. The
structured result retains `count_fit`, `occurrence_logits` and
`occurrence_loglik`. The likelihood and degrees of freedom include
both components. The observation count includes measured zeros.

The standalone hurdle NB model keeps its shared size convention.
The structured hurdle Poisson route keeps its existing result type
and parameter count.

## 3a. Decisions and Rejected Alternatives

Reuse the audited count engine, the occurrence fit and the named
rank selectors. Initialize the structured count sizes at one, as
in the archived component grids. The size and curvature screens
apply to the IC fits, CV training fits and full-data CV refit.

The observed conditional weight includes the derivative of the NB2
link-scale score in addition to the expected information. It can
be negative for a measured count of one. The count engine evaluates
the determinant of the joint precision, including the latent
prior. See the coevolution G30 fixed-coordinate alignment.

## 4. Files Touched

- `src/structured_hurdle_poisson_rank.jl` and
  `src/structured_rank_selection.jl`
- `test/auto/test_structured_hurdle_nb2_rank.jl`
- `docs/dev-log/check-log.md` and this report

## 5. Checks Run

Julia 1.13.4 and BLAS each used one thread. The focused run passed
340 assertions, including 20 on the new route and regressions of
the two standalone hurdle fits and named count selectors. The
reader-source check passed for 24 files.

The sparse mask control reproduced the native count component's
size diagnostic. Its 392
measured responses included 219 positives. The rank-zero IC row
flagged traits 2 and 4. Training folds 1 and 4 flagged traits 2
and 4. Folds 2 and 3 also flagged trait 5. All held scores and the
CV winner were withheld. The 294/98 measured fold counts and the
positive counts remained in the candidate table. Both automatic
shortcuts returned `nothing` and logged those same diagnostics.

The matched-zero rank-zero pilot qualified 25 parameters at
784 measured responses and 392 positives. Its cell BIC differed
from the archived Julia component pilot by `2.73e-12`, and the
largest difference across its four held scores was `2.85e-13`
log units. Each fold split the measured data 588/196 and the
positive outcomes 294/98.

The principal Julia grid qualified four IC candidates and 16
held folds. Cell BIC selected (0, 1) and blocked CV selected (0, 2).
The counts were 30, 34, 35 and 39 parameters at ranks (0, 1),
(0, 2), (1, 1) and (1, 2), respectively. The explicit held
scores were identical to Julia's archived G30e component scores.
Both automatic shortcuts matched the explicit tables and selected
fits. The independently fitted R component scores differ from the
Julia held scores by up to `5.45e-5` log units.
The measured comparison was estimated at 8–16 minutes and capped
at 25 minutes.

At the Julia fitted coordinates, independent Python rebuilt four
IC likelihoods within `3.60e-11` log units and 16 fitted held
scores and component likelihoods within `6.54e-11`. Fitted
training sizes ranged from 0.378 to 9.834. The smallest independent
observed count weight was `-0.01910`. At ranks (0, 1) in fold 1,
changing a held count from 15 to 17 changed the held score by
`-0.285864782308`. Changing a zero to two changed it by
`-2.16919793530`. Both changes preserved the training parameters
and likelihood exactly. Their independently scored changes
matched within `4.55e-13` log units.

Receipts are in
`~/local-scratch/lanes/rank-preview-hurdle-nb2-julia/`.

## 6. Tests of the Tests

The named masked `HurdleNB()` test was rejected at parent
`05def091a`. The staged checks exercise the likelihood and count
bases, the signed curvature value, derived missingness and invalid
public inputs. They also exercise the retained rows for unqualified
count fits and occurrence-only scoring for a zero-only held block.

## 7a. Issue Ledger

Coevolution G30a–G30e record the likelihood alignment, independent
fixed replays, sparse control, matched-zero fit and component
grids. G30f compares the two public implementations with independent
replays at the package-fitted coordinates.

## 8. Consistency Audit

The matched-zero grid keeps the archived positive counts, all
measured trait positions, kernels and fold groups. A positive cell
contributes to occurrence and the positive-count log likelihood.
When a held fold contains only measured zeros, the positive count
data in the training and joint evaluations are identical. The
held count term is exactly zero.

## 9. What Did Not Go Smoothly

The original 14-positive synthetic zero-only example reached the
native size diagnostic across its training folds. Its failed
scores were retained. The focused scoring test uses a larger
generated set with a finite fitted size to exercise a qualified
zero-only held score.

The initial receipt exporter used the 80-column design from before
the zero-replicate expansion. The public selectors and shortcuts
had already qualified with the 160-column design. The exporter
failure is archived. The endpoint-only rerun used the measured
matrix dimensions and recovered all 16 fitted-point receipts
with the same verified likelihoods and unchanged Julia source.

## 10. Known Residuals

The named interface supplies rank comparisons and point estimates.
The paired tutorial, full package suite, prediction and
post-selection uncertainty remain separate checks. This report
passed its structure check. Repository-wide closeout encountered
the pre-existing malformed gate in `.unlazy/totoro-t4-p6-grid/GATES.md`.

## 11. Team Learning

The occurrence model determines which cells count for BIC, and the
count model determines which cells evaluate the truncated mass and
its curvature. Compare both bases at every fold.

Golden Set uses the sparse boundary mask, the matched-zero grid
and one zero-only held fold with a qualified count training fit.

## 12. Cross-Product Coverage

Covers named structured hurdle NB2 with intercept-only occurrence
and covariance ranks on the positive-count predictor.

This slice does NOT cover a ranked occurrence field, covariate
effects in either component, mixtures of hurdle families, or
post-selection prediction and uncertainty.
