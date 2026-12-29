# Inspecting known-SD Gaussian fixed-mean profiles

## 1. Goal

Match the pinned R inspection report and drawn profile on complete
Gaussian dependent unit fits in both formula layouts.

## 2. Implemented

Ordinary `confint_inspect` reports sampled curve coordinates,
interpolated bounds, Wald comparisons and diagnostic flags. Its
SVG plots draw evaluated points, the estimate, likelihood cutoff
and available bounds. The explicit SE setting removes Wald
comparison. A restricted grid reports missing profile bounds
where it fails to reach the cutoff.

## 3a. Decisions and Rejected Alternatives

Use the adaptive grid and signed square-root-deviance interpolation
to reproduce the pinned inspection report. Direct `confint` solves
the likelihood cutoff separately. Evaluate curve ordinates at their
representable parameter coordinates. A numerical profile failure
returns the diagnostic report with missing bounds.

## 4. Files Touched

The Gaussian dependent fit shares its floor likelihood helper.
A separate source file contains the inspection table and SVG.
Paired scripts and an automatically discovered native test cover
the new route. The parity guide shows wide and long examples.

## 5. Checks Run

The paired suite passed 776 assertions and the native suite
passed 21. Another 269 neighboring Gaussian profile checks passed.
R drew ten PDF figures and Julia drew ten SVGs. The examples
matched nine reported values within 4.3e-8 after cleaning both
sessions. The local build checked the source hashes,
39 Julia pages and 25 navigation targets. The existing 369-page
R naming candidate passed its rendered audit.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The paired tests check the actual shared likelihood coordinates
as well as the grids centered at each fitted mean. They verify
plot vertices and markers against R layers. The clipped,
skipped-SE and failed cases check which marks and bounds are
available. Native controls cover tiny and large coordinate
scales and a numerical failure in profile preparation.

## 7a. Issue Ledger

Two scoped cases record the ordinary inspection report and
its text display. The ledger now has 986 cases covering 188
of 284 pinned keys. Both deletion controls detected the missing
registration.

## 8. Consistency Audit

The full, clipped and skipped-SE SVGs were checked visually.
The clipped report draws the available profile endpoint and
still shows both Wald endpoints. The displayed legend reflects
which comparisons are available. The confirmed numeric checks
split the plotted interval from the exact-cutoff calculation.
The independent review cleared both corrected numerical cases.

## 9. What Did Not Go Smoothly

At large means a mathematical step can round back to the same
displayed coordinate. The sampler advances to a representable
point before evaluating it. At tiny scales the squared relative
offset can overflow. The new log formula keeps the SVG finite.
The local site was rebuilt after both corrections.

## 10. Known Residuals

The comparison covers the checked fixed-mean targets and controls.
It leaves unverified model families, other target kinds, and
the wider parity and package test gates open. The next reference
checks confirmatory loading profiles and plotted likelihoods.
Five moved loading objectives matched pinned R within 3.5e-13
on the adjacent fitted Gaussian model.

## 11. Team Learning

An inspect plot should attach one ordinate to the parameter
coordinate it actually displays. If the sample never brackets
a cutoff, leave the corresponding marker off the figure.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: two layouts, covariance floor, clipping, skipped
SEs, explicit budget, finite display and structured failure.

## 12. Cross-Product Coverage

The paired checks use complete unweighted Gaussian dependent
unit fits with a positive supplied observation SD.

Does NOT cover estimated observation SD, other covariance
structures, missing training responses or likelihood weights.
