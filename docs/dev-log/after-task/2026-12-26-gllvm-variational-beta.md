# Beta variational fitting with separate response precisions

## 1. Goal

Fit the wide Beta model through ordinary `gllvm`, with one precision
per response and the same latent posterior as pinned R.

## 2. Implemented

Use `family = GLLVModels.Beta()` and `integration = :va` on the
quoted wide formula. The route fits a logit conditional mean to
measured proportions strictly inside the unit interval. The
summary table reports `log_phi_beta` in response order. Rank two
retains the full per-unit posterior covariance. An entirely
unmeasured unit keeps the standard-normal score posterior.

## 3a. Decisions and Rejected Alternatives

The wide variational fit uses one precision per response. The
low-level `fit_beta_gllvm_va` retains its shared precision.
Construct the two shapes from separate log probabilities to
preserve their values in both tails of the logit.

## 4. Files Touched

`src/va_beta.jl` adds the conditional density and variational
expectation. The wide fit dispatch uses the shared response-scale
profiler. The public fitting help, README, API page and paired
guide show the new workflow. The scalar checks run from the
existing native Beta test file as well as the paired Julia oracle.
The math and pinned R source are documented in
`docs/dev-log/decisions/2026-12-26-gllvm-variational-beta.md`.

## 5. Checks Run

The R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
All 297 tracked runtime files match the source used to build the
oracle. Its installed library matches the archived build, and
the installed and compiled-copy variational templates match pinned
R. The Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.
Three paired fits passed 156 focused checks. A further 290 distinct
NB2, Gamma, native Beta and missing-response regressions passed.
The paired ELBO differences were at most 5.07e-9, and the largest
difference in a fitted precision was 3.41e-5. Both exact tutorial
blocks ran in fresh processes and rendered. Their largest paired
difference was 4.22e-6. The strict Julia site verified 15 source
hashes, 39 pages, 25 navigation targets and the Beta API link.
The existing R family, variational fit and score references
were checked.

## 6. Tests of the Tests

The fixed-coordinate check uses R's retained model parameters and posterior.
Independent refits compare precision, loading covariance, scores
and posterior SDs. Separate derivative checks use automatic
differentiation and 256-bit reference values. The support tests
reject both endpoints and distinguish them from missing values.

## 7a. Issue Ledger

Fifteen scoped cases bring the ledger to 474 verified cases across
106 of 284 entries. That includes the default Beta constructor as
used by this fit. There are 178 entries without scoped checks.
The export and S3 deletion controls still detect missing keys.

## 8. Consistency Audit

The displayed log precision follows the formula order. The guide
shows how to convert it to the natural scale. Named score rows
match training unit IDs. Conditional posterior SD, fitted
precisions and the variational objective have separate fields.

## 9. What Did Not Go Smoothly

The first scratch fit reached trial steps where one computed
shape underflowed. The conditional evaluator now rejects these
steps cleanly. At logit 40, the older clipped Beta node differs
from the stable node by 12.37 log-density units. At very small
positive shapes, the scaled score avoids an infinite reciprocal.
A second probe exposed cancellation in the precision score when
only one shape was large. The new log-ratio calculation passed
the added asymmetric cases. I rebuilt the Julia site after this
change.

## 10. Known Residuals

The full package suite and final two-site acceptance remain open.
The explicit wide Beta workflow covers the logit mean.
The Julia distribution constructor keeps its established signature.
The remaining variational families and fixed-effect Wald route
stay open.
The grouped beta-binomial probes match the rank-one and rank-two
R objectives within 9.24e-9. The ordinary fit for that family
remains open.

## 11. Team Learning

Compare the two shape calculations when reusing a Beta likelihood.
Subtracting a rounded mean from one can lose the smaller shape.
The variational optimizer needs a stable score there as well.

Memory receipt: D-392 and the GLLVM Beta variational agent log.
Golden Set: both ranks, measured and missing proportions, strict
endpoints, full score covariance, and small- and large-shape scores.

## 12. Cross-Product Coverage

Wide Beta-logit variational fits at ranks one and two, complete
or masked responses, per-response precision, and posterior scores.

`does NOT cover`

Other remaining variational families, fixed-effect VA-Wald,
interval calibration or full two-site acceptance.
