# After Task | Structured hurdle Beta ranks

## 1. Goal

Fit and compare named covariance ranks for the positive component of a
hurdle Beta model. The named Julia selector and automatic shortcut use
the original measured outcomes for information criteria and blocked CV.

## 2. Implemented

The named rank entry points accept `BetaHurdle()`. A measured response
can be zero or strictly between zero and one. An intercept per trait
models occurrence, and the native masked Beta fitter estimates a
logit-mean intercept, precision and source covariance for each trait.
The fit retains `positive_fit`, the occurrence logits and the
occurrence log likelihood. The named count-hurdle fits retain their
`count_fit` fields.

The held score adds occurrence log mass to the change in the positive
Beta log likelihood from adding the held interior proportions. Both
use only training estimates. A zero-only held block has exactly zero
contribution from the positive component. Log scores for held
interior proportions can be positive.

## 3a. Decisions and Rejected Alternatives

Use the normalized occurrence and interior Beta likelihoods from the
audited component comparison. Keep the observed Beta curvature and
estimate a precision per trait. Use the existing structured positive
fit's precision and convergence diagnostics. The standalone Beta
hurdle fitter retains its own shared precision convention.

## 4. Files Touched

- `src/structured_hurdle_poisson_rank.jl` and
  `src/structured_rank_selection.jl`
- `test/auto/test_structured_hurdle_beta_rank.jl`
- `README.md`, `docs/src/rank-selection.md`,
  `docs/dev-log/check-log.md` and this report

## 5. Checks Run

Julia 1.13.4 and BLAS each used one thread. The focused run passed
191 assertions. These include 31 public hurdle Beta checks and
regressions for the masked Beta, named Poisson and NB2 hurdles,
and standalone Beta hurdle fits. The reader-source check passed
for 24 files.

The principal measured run was estimated at 6–13 minutes with a
20-minute cap. The public explicit comparison qualified four IC
candidates and 16 held folds. The four parameter counts were 30,
34, 35 and 39. Each fold used 588 training and 196 held outcomes,
including 294 and 98 interior proportions. Both cell BIC and
blocked CV selected (0, 2), with cell BIC 788.655901 and CV loss
312.173362. All measured IC and held scores matched the archived
Julia component baseline exactly. The automatic shortcuts matched
the explicit fits, eligibility and scores. The run, including the
16 endpoint fits and two perturbation fits, took 12 minutes 19
seconds.

Independent scoring matched four fitted IC likelihoods within
`1.16e-11` log units and 16 fitted training, joint and held
likelihoods within `2.45e-11`. At ranks (0, 2) in fold 1, trait
1's held measurement 3 changed from 0.307070430483399 to
0.32282817219335963. The held log score rose by
`0.0821078647532`. Updating measurement 4 from zero to 0.31 raised
the score by `0.289424007241`. Both perturbations preserved the
training parameters and likelihood exactly. The independent
held changes matched within `9.67e-13` log units.

The local receipts are under
`~/local-scratch/lanes/rank-preview-hurdle-beta-public-julia/`.

## 6. Tests of the Tests

The named masked test failed at family admission on parent
`ef11cb769`. The staged tests check support, measured-cell BIC,
precision output, missingness, positive held log density, and
zero-only held scoring. They also check that a required failure
remains in the selected-fit shortcut's table and leaves its
return value empty.

## 7a. Issue Ledger

Coevolution G31a–G31d record the observed-curvature scalar reference,
fixed replays, native component pilots and component grids. G31e
pairs the named package interfaces and their fitted-point replays.

## 8. Consistency Audit

The measured layout pairs each archived interior proportion with a
zero in the same group. Both copies of each originally omitted cell
stay masked. The positive likelihood sees only measured interior
proportions, while the occurrence likelihood and cell BIC see every
measured outcome.

## 9. What Did Not Go Smoothly

The parent selector refused a named masked `BetaHurdle()` before
fitting. The RED receipt records the original error.

## 10. Known Residuals

The named workflow covers point fits and rank comparison. Integrated
tutorial execution and the full package suite are separate checks. The
report structure check passed. Repository-wide closeout stopped at the
pre-existing malformed gate in `.unlazy/totoro-t4-p6-grid/GATES.md`.

## 11. Team Learning

The measured mask, positive mask and group assignments need separate
checks. A hurdle fit must use the measured denominator even when the
positive mask is the input to its structured covariance fit.

Golden Set uses the matched-zero five-trait fixture, the signed
scalar reference and held cases with zero-only and positive density.

## 12. Cross-Product Coverage

Covers named structured Beta hurdle with trait-specific occurrence
intercepts and precision, and source ranks on the interior proportion.

This slice does NOT cover an exact one, ranked occurrence fields,
new links, mixed hurdle families or post-selection inference.
