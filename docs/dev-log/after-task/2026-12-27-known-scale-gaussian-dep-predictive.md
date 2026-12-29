# Predictive checks for known-SD Gaussian units

## 1. Goal

Compare the plotted predictive checks for the complete Gaussian
dependent unit model in the pinned R and ordinary Julia workflows.

## 2. Implemented

Julia now draws exact and simulation-rank normal Q–Q plots,
observed and pooled simulation density overlays, and grouped
means, medians and zero fractions for the known-SD fit. Both wide
and long formulas use the same entry point. Fifty conditional
draws is the default. The explicit marginal option reuses the
fitted-draw sign and unit order controls.

## 3a. Decisions and Rejected Alternatives

The new method uses the existing diagnostic plot types and accepts
`response`. The diagnostic source tables carry the R output keys
`trait` and `trait_id`. A rootogram requires count responses.
Density binning uses coordinates relative to the lower bound so
bandwidth padding survives a large response offset. A transparent
observed ring keeps the narrow simulation interval visible.

## 4. Files Touched

The Gaussian dependent fit file owns the new dispatch. The shared
predictive renderer contains the two plotting corrections. The
`known_scale_gaussian_dep_predictive` oracle pair tests the rendered
layers and refusal cases. The multinomial oracle qualifies its
categorical data constructor. The parity guide shows both layouts.

## 5. Checks Run

The focused suite passed 297 assertions. The pinned R and R
naming candidate produced identical diagnostic tables and layer
coordinates. R drew 16 reference PDFs for each runtime. The
known-SD simulation and integrated-source regressions passed
249 and 90 assertions, respectively. The multinomial renderer passed 344 assertions.

Clean guides agreed on 64 Q–Q points, 512 values on each density
curve, and four grouped rows. The largest gaps were 9.77e-15,
4.36e-7 and 5.11e-15, respectively. The build verified the guide and data,
39 rendered Julia pages and 25 navigation targets. The existing
369-page R naming candidate also passed its rendered audit.

R pin `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

The reference builds actual plots and exports each layer after
construction. The Julia tests check source rows and rendered marks
separately. A reversed long input checks original row identity.
The default density check omits the draw count. A signed marginal
case checks that conditioning changes the simulation intervals. A
density fixture puts 63 values at 1e16 and the last one one float
step higher, where the former padding rounded away.

## 7a. Issue Ledger

Four scoped cases were added for the existing predictive-check
export. The ledger has 979 cases on 185 of 284 pinned keys.
Removing either an export or an S3 registration failed inventory
verification. Another 99 keys still have no scoped evidence.

## 8. Consistency Audit

The SVG inspection checked the Q–Q reference line, both density
curves and the grouped intervals. The R grouped plot and the Julia
plot use the same four values. The fitting syntax in the guide
uses `responses(...)` for wide data and `response` for long data.
The review cleared the scoped predictive checks after the density fix.

## 9. What Did Not Go Smoothly

The first grouped Julia render hid short intervals under opaque
observation markers. Transparent rings exposed the marks without
moving the data. A neighboring regression also needed an explicit
`CategoricalArrays.categorical` call because both packages export
`categorical`.

## 10. Known Residuals

The Gaussian fit-health report, profile intervals, fitted-mode
uncertainty, and omitted-scale model remain open. The next
reference probe verified a 14-row R fit-health report on each
layout. Its fixed mean covariance matched the closed-form result
within 1.2e-9. The report's restart and gradient fields describe
the optimizer that R ran. The full score at R's coordinates matched
the analytic calculation within 1.60e-13. The project-wide suite
and release checks remain part of the open parity goal.

## 11. Team Learning

Check plots at the scale where they will be read. Numerically
correct intervals can disappear beneath an opaque point, and
grid padding can disappear in arithmetic on a large offset.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: both layouts, exact and ranked Q–Q, conditional and
marginal grouped summaries, default density draws and count refusal.

## 12. Cross-Product Coverage

The paired fixtures use complete unweighted Gaussian training
data with one response vector per unit and known observation SD.

Does NOT cover missing training responses, likelihood weights,
estimated observation SD or any other fitted covariance structure.
