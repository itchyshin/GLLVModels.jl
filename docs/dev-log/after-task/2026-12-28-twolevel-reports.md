# Variance and score covariance in replicated Gaussian fits

## 1. Goal

Report the fitted variance decomposition and full latent score
covariance through the ordinary Julia API for both data layouts.

## 2. Implemented

The replicated fit methods now report variance shares, latent
covariance, residual splits, ICC, communality and repeatability.
`ordination_uncertainty` reports one score covariance block per
fitted record or unit. Its default accounts for fitted parameter
uncertainty. `parm_uncertainty=false` gives conditional covariance
at the fitted parameters.

## 3a. Decisions and Rejected Alternatives

Variance shares include known observation error when supplied.
ICC and repeatability use the latent tiers. VP keeps active
components whose fitted variances are all zero, while the
proportions report omits such columns. The two reports match
their respective pinned R contracts. A binding unique variance
can leave point estimates usable and Wald inference unavailable.

## 4. Files Touched

Replicated fit dispatch, score and variance methods, paired
oracle, native regression, the parity guide and its ledger.

## 5. Checks Run

All 460 paired, 72 native and neighboring, and 54 clean tutorial
checks passed. Independent fits tested the point variance reports.
The Wald and full score covariance comparisons used shared fitted
coordinates. The R pin was
`217a2e6b3408e050da44018af4387ef4a8a3dc96` and the local Julia base
was `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

The corrected R candidate passed its 369-page local audit.
Julia rendered 39 pages and passed 25 navigation targets.

## 6. Tests of the Tests

Verify a truly zero component stays in VP and disappears from
the proportions table. A known SD of 0.6 binds the within-unit
variance floor and exercises the Wald refusal. The six-response
rank-two fixture tests off-diagonal covariance across both tiers.
The independent numeric review checked denominator selection,
the Wald propagation and the covariance axis order.

## 7a. Issue Ledger

Eight cases bring the inventory to 1,036 scoped cases on 197
of 284 pinned keys. Both inventory deletion controls passed.

## 8. Consistency Audit

Both reader examples start from the same replicated observations.
The guide distinguishes the latent denominator from observation
error and demonstrates both covariance modes on the fitted scores.
Existing raw-matrix Julia methods keep their defaults.

## 9. What Did Not Go Smoothly

Review found that the first proportions implementation retained
the zero columns that VP is required to keep. The two public views
now apply their own column rules and the native regression exercises
the difference directly.

## 10. Known Residuals

Inference with binding unique variance remains limited to the
reported point or conditional outputs. Profile and bootstrap
intervals on this route and the public ordination plot are open.
The full Julia test suite remains outstanding.

## 11. Team Learning

Check each variance denominator against an explicit fit with
positive supplied observation error. Score standard errors only
check the diagonal. A rank-two fit also tests the axis order and
the off-diagonal covariance used by plotted ellipses.

Memory receipt: D-392 and D-394.
Golden Set: both layouts, interior and binding known observation
SD, a zero component, and rank-two score covariance for each tier.

## 12. Cross-Product Coverage

Complete replicated Gaussian formulas in wide and long form,
two fitted tiers, interior Wald reports and boundary point
reports. Other fit classes and interval methods remain open.
<!-- check-after-task.R scope marker: does NOT cover -->
