# Controlled Gaussian and NB2 formula migrations

## 1. Goal

Check that the formula route reproduces released matrix behavior with
explicit fitting controls and document which call shapes still forward.

## 2. Implemented

The Gaussian regression compares a complete hand-built design with the
ordinary formula. It checks response intercepts, a shared slope, one fixed
coefficient, an offset and explicit BFGS controls. The NB2 regression
compares the direct matrix fit with the formula's explicit shared
dispersion, including an offset and a mask. The released profile-curve
alias now identifies the replacement call in its warning.

## 3a. Decisions and Rejected Alternatives

Keep direct matrix calls for arbitrary designs and preserve the
historical per-response Gaussian EM route. A Gaussian formula with
an explicit design reaches L-BFGS on the per-response-variance route.
Keep the NB2 formula's per-response default and show how to select the
matrix fitter's shared dispersion explicitly.

## 4. Files Touched

Updated the profile forwarding warning, the alias and migration tests,
the API and three reference pages, the public-workflow register and the
parity and engineering logs.

## 5. Checks Run

Julia passed 40 model migration assertions and four profile assertions,
with deprecation warnings enabled. The archived Julia v0.3.0 replay
verified 193 tracked project and source files. All 434 saved values across
the two original matrix calls were byte-identical to the current matrix
responses. The standalone migration excerpt rendered and the reader
checks passed.

## 6. Tests of the Tests

The Gaussian capped fit executes one iteration and reports failure to
converge. In the NB2 mask check, changing three hidden counts to 1,000
leaves the fitted quantities unchanged. The legacy profile alias test
now compares all returned curves as well as checking the warning.

## 7a. Issue Ledger

The advanced fitter migration scope remains in G5. The released alias
inventory and verified matrix cases are recorded in the public workflow
register. The nine externally assigned API keys remain open.

## 8. Consistency Audit

The reference pages distinguish the two-argument covariance comparison
from the reference-matrix method, the two-positional profile alias from
the one-argument readiness registry, and exploratory loading intervals
from confirmatory profiles.

## 9. What Did Not Go Smoothly

The prior per-response Gaussian row was still marked open despite a
55-check receipt. That comparison now documents both algorithms and the
matrix entry point. The complete controlled Gaussian fixture converges
from its starting value, so the one-iteration fit supplies the separate
optimizer stopping check.

## 10. Known Residuals

Only the tested designs and controls have matrix-to-formula equivalence
here. The integrated package suite and both site builds remain pending.

## 11. Team Learning

Compare warning text and returned values separately when a former alias
now shares its generic with a different one-argument result.

## 12. Cross-Product Coverage

This migration check compares native Julia fits at the released and
current revisions. It does NOT cover R JuliaCall, arbitrary matrix
designs, or profile refits under an explicit optimizer.
