# Grouped binomial training-design access

## 1. Goal

Match the explicit R Julia-engine view of the training frame, fixed
design and terms on the checked grouped binomial route.

## 2. Implemented

Ordinary Julia keeps the measured success and failure columns and
the fitted response indicators when training data are retained.
Passing `rule = :gllvmtmb_julia` to any of the three accessors returns
the same training-data refusal as an actual R JuliaCall fit. The rule
also applies to the bare binomial fit. The native bare call still
raises `MethodError`.

## 3a. Decisions and Rejected Alternatives

The explicit rule describes the object that R actually returns. That
object lacks formula and training data even when the bridge fit can
predict on its original cells. The retained Julia frame therefore
keeps its native data and uses the refusal only when requested.

## 4. Files Touched

The method dispatch is in `src/r_api.jl` and
`src/r_api_count_missing.jl`. The focused oracles are
`bridge_binomial_training_frame.R` and `bridge_binomial_training_frame.jl`.
The README, Julia API guide and paired training-design section describe
the two views.

## 5. Checks Run

Pinned and naming R each fit 400 measured cells through genuine
JuliaCall. Their fit, accessors and probability files are identical.
Both use 392 residual degrees of freedom and all three accessors return
the same R condition. Julia passed 37 focused comparisons on the
retained and bare calls. The pinned trial data are identical to the
earlier simulation evidence. The adjacent Poisson and Gaussian tests
passed all 107 assertions.

## 6. Tests of the Tests

Confirm both missing fields on the actual R object and compare the
reconstructed Julia design with an independent response-indicator
matrix. Check success and failure counts by their fitted response
labels. Formula terms contain vector storage, so compare their fitted
terms and rendering independently of object identity.

## 7a. Issue Ledger

The three checked bridge accessors extend the case inventory. DS70
still has other fit classes to check. The broader TF3 and TD3
training-data gates remain open.

## 8. Consistency Audit

The R refusal is triggered by the absence of two fields. Julia's
frame, fixed design and terms continue to use the measured data.
The retained Poisson regression checks that those ordinary accessors
and their explicit rule stay compatible.

## 9. What Did Not Go Smoothly

The first probe expected strings for the Julia wide response
labels, which are symbols on this fit. The fixture now checks the
actual native type and compares the keyed labels across engines.

## 10. Known Residuals

The scope label `does NOT cover` applies to other grouped families,
different R bridge object layouts and refit support.

## 11. Team Learning

For a bridge object, fit convergence and retained formula state are
independent. Check fields and accessor conditions on the actual fit
before using a simulated payload as a parity reference.

## 12. Cross-Product Coverage

The checked grouped binomial fit has unequal trials and complete
measurements. The existing paired Poisson and Gaussian bridge reports
provide independent evidence for their own cases. The scope label
`does NOT cover` applies to grouped binomial bridge fits with missing
trials.
