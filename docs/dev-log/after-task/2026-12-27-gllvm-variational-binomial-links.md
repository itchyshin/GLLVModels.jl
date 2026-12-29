# Wide variational binomial links and JJ evaluation

## 1. Goal

Use ordinary wide `gllvm` for the probit, complementary log-log
and explicit logit JJ models checked against pinned R.

## 2. Implemented

The binomial route accepts its link explicitly. Probit and
complementary log-log use Gauss–Hermite integration. Logit GH
remains the default. An explicit `va_eval_method = :jj` selects
the logit Jaakkola–Jordan bound. Its summary reports `ELBO_JJ`,
and the public posterior accessor returns point scores.
The include policy keeps zero-trial cells as unmeasured positions.

## 3a. Decisions and Rejected Alternatives

The logit default keeps the existing algorithm and fitted type.
The new evaluator stores its link and reports the bound it
computed. Pinned R refuses `getLV(se = TRUE)` under JJ, so
Julia matches that refusal. Pinned public controls refuse the
lower-level probit AC and AC2 evaluators.

## 4. Files Touched

The new binomial-link kernel, ordinary formula dispatch and fit
display implement the evaluation choices. The paired fixtures,
score tests, help, guide, README and math note cover the
supported calls and results.

## 5. Checks Run

Five pinned fits passed 128 paired checks. Another 27 numerical
and admission comparisons and 959 distinct regression checks
passed. The largest paired objective, implied covariance and
conditional SD differences were 9.49e-9, 2.81e-6 and 3.78e-6.
Both tutorials ran and rendered with maximum numerical
difference 8.83e-6. The strict Julia build verified 24 source
hashes, 39 pages, 25 navigation targets and the new guide link.
Existing R evaluator, variational and score references passed.

The clean R pin was `217a2e6b3408e050da44018af4387ef4a8a3dc96`,
the Julia base was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`,
and reference main was `36dde4a1a6b024b360dea3f23d1d3f5eb97668bd`.

## 6. Tests of the Tests

The numerical reference computes the grouped log probability
and derivatives with 256-bit arithmetic. The retained-coordinate
checks compare independently optimized R fits with Julia's
site objective, plus finite differences of the posterior layout.
Model comparisons check the covariance and projected latent
location without relying on the optimizer's sign convention.

## 7a. Issue Ledger

Sixteen added cases bring the ledger to 625 across 110 of 284
keys. The export and S3 deletion controls passed. Another 174
keys have no scoped case. DS24 records these fitted routes.

## 8. Consistency Audit

The tutorial uses `responses(...)`, `unit`, the two GH links
and explicit JJ. The public summary indicates the evaluator
and objective type. Both checked GH links leave an
unmeasured unit at its prior and report its fitted grid positions.

## 9. What Did Not Go Smoothly

The first paired script requested score SDs for JJ. Pinned R
refused them while still returning point scores. The production
route and paired tutorial now match that distinction.

## 10. Known Residuals

This checkpoint covers the checked grouped trial models and
the pinned public evaluator options. Mixed-family fits,
additional variational inference, the full package suite and
final two-site acceptance remain open.

## 11. Team Learning

Compare the evaluator label, objective and uncertainty
admission independently. The public accessor can support point
scores even when it refuses score SDs for that evaluator.

Memory receipt: D-392 and the GLLVM binomial-link variational agent log.
Golden Set: grouped trials, zero-trial unit, both GH links,
the JJ bound, score refusal and the fitted grid.

## 12. Cross-Product Coverage

Wide grouped binomial rank-one and rank-two GH probit and
complementary log-log fits, plus the checked rank-one logit JJ.

`does NOT cover`

Mixed-family fits, fixed-effect VA-Wald,
calibration or final two-site acceptance.
