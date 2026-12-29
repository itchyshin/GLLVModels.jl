# Fixed-effect Wald inference for Gamma variational fits

## 1. Goal

Verify ordinary fixed-effect covariance and intervals on a complete
rank-one Gamma variational fit.

## 2. Implemented

The ordinary Julia `vcov` and `confint` methods retain the necessary
Gamma training data. The profiled information includes all fitted
log shapes and local posterior parameters. The public report keeps
its native selectors, 95% default and uncalibrated metadata.

## 3a. Decisions and Rejected Alternatives

Compute one local information block per unit and profile its posterior
coordinates. Invert the full global information before extracting the
fixed-effect block. Holding all fitted shapes fixed would instead
condition on their estimates. On this case it reduces the largest
fixed-effect variance by about 0.000140.

## 4. Files Touched

The information calculation is in `src/va_wald.jl`. The three
`gamma_va_wald` oracle files and the native Gamma regression verify the
method. The public API documentation records its tested scope.

## 5. Checks Run

Pinned R used 700 measured cells on 140 units. The independent
analytic expected log density and posterior contribution reproduced the
negative ELBO to 3.57 × 10⁻¹¹. The full 15-coordinate covariance
agreed within 7.59 × 10⁻¹¹ at R's fitted state. All 12 checks passed.
The live Julia fit passed 23 public comparisons. Its fixed covariance
agreed within 3.52 × 10⁻⁹ and default Wald endpoints within
2.63 × 10⁻⁷. All 119 neighboring fitted variational checks passed, along with 22
native Gamma assertions.

## 6. Tests of the Tests

The independent calculation works from the analytic Gamma log
density and the local normal posterior. It compares the full global
covariance before inspecting the fixed-effect block. The interval
test verifies numerical order and duplicate endpoints separately
from the names printed by the engines.

## 7a. Issue Ledger

The verified Gamma case extends the existing covariance and interval
keys. DS11 continues to cover other variational inference classes.

## 8. Consistency Audit

The five fitted shapes contribute nuisance uncertainty. Wald intervals
carry the uncalibrated marker and differ from the posterior SDs of
individual scores. The variational fit still refuses log likelihood
and profile intervals.

## 9. What Did Not Go Smoothly

Pinned R adds a suffix to a duplicate selected row name. Julia keeps
repeated literal names. The repeated endpoint values agree. The first
neighboring regression command used the parent fixture directory.
It passed after using the verified fixture subdirectory.

## 10. Known Residuals

The scope label `does NOT cover` applies to rank-two or masked Gamma
paired inference, calibration, and the separate bootstrap work.

## 11. Team Learning

Compare the full information with dispersion included. Fitting
shapes and then holding them fixed in the covariance calculation
changes the uncertainty even at identical fitted coordinates.

## 12. Cross-Product Coverage

The checked reports cover complete rank-one Gamma fixed effects and
the existing Gaussian, Lognormal, Poisson and binomial regressions.
The scope label `does NOT cover` applies to other response families,
bootstrap intervals and latent-score uncertainty.
