# Poisson known sampling covariance through the formula interface

## 1. Goal

Match the pinned R ordinary Laplace Poisson model with known
sampling covariance in wide and long formulas.

## 2. Implemented

Ordinary Julia `gllvm` uses the existing known-covariance
Poisson fitter. The wrapper reports log-scale coefficient uncertainty,
the likelihood and information criteria, and keyed predictions.
Training predictions can include the sampling-effect modes.
Fresh rows use the fitted fixed design. Both legacy sampling
formula spellings work on the same fitted model.

## 3a. Decisions and Rejected Alternatives

The sampling matrix follows the retained observations on both axes.
In wide data the units lead and the declared responses repeat within
each unit. The Poisson marginal has no fitted residual scale.
The default `predict` result uses the log link, and `fitted` gives
expected counts. The explicit response prediction exponentiates
the conditional link. Fresh predictions warn about the unavailable
sampling effects unless the caller requests fixed means.

## 4. Files Touched

The ordinary known-covariance dispatch and wrapper, paired scripts,
native tests, API reference, structured-dependence guide, parity
tutorial and evidence ledger. Numerical solver ownership is separate.

## 5. Checks Run

351 paired Poisson and 351 paired Gaussian checks passed. The
largest Poisson training prediction gap was 8.63e-8. The 20 native controls
and 225 neighboring known-covariance checks passed. The paired tutorial passed 15 checks in
clean sessions, with a maximum count gap of 6.92e-6 under default R
optimizer settings. The local audit checked 39 Julia pages,
25 navigation targets and the existing 369-page R candidate.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The fixed and conditional link and response scales have separate
assertions. The native test reconstructs the conditional mode
score from the fitted sampling covariance and count residual.
The paired controls exercise incorrect covariance order, dimension
after dropping rows, legacy spelling and a fresh response subset
that omits the training baseline. Poisson refuses negative and
fractional observations.

## 7a. Issue Ledger

Added three scoped Poisson cases for `meta_V` and its legacy
spellings. The ledger now has 996 cases on 193 of 284 keys.
Both inventory deletion controls passed.

## 8. Consistency Audit

The exact clean examples exercise both response layouts. The
rendered guides link from the public API and the structured-dependence
reference. Gaussian results were checked again after sharing the
formula frame and prediction methods.

## 9. What Did Not Go Smoothly

The first test assumed a response-scale default for an R prediction.
The pinned default is the link scale. The corrected tests verify
each scale, and ordinary Julia uses the same default on this route.

## 10. Known Residuals

The check covers ordinary unweighted Laplace ML for a separate
known sampling covariance on the Poisson log predictor.
The full parity goal and package suite remain open.
Two named Gaussian kernels with observation SD fixed at zero
are the next fit route. Their R wide and long probes already run.

## 11. Team Learning

Check default prediction scale independently of the family link and
of the fitted-value accessor. Verify mode reports with the conditional
score so a correct marginal likelihood cannot hide an incorrect mode.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: both layouts, dropped responses, two
prediction scales, conditional score, fitted design and legacy markers.

## 12. Cross-Product Coverage

Poisson known sampling covariance with fixed means and a shared
predictor on the checked long model. Gaussian known-covariance
regressions cover the shared public wrapper.

Does NOT cover other count likelihoods, weighted fitting, structured
kernels or fresh conditional sampling effects.
