# Random-effect SDs for retained long Gaussian fits

## 1. Goal

Read the fitted Gaussian unit-effect SDs from either input layout
through ordinary `gllvm` and `getREsd`.

## 2. Implemented

On complete long data, `pervar = true`, `keep_data = true` and a positive
`fixed_residual_sd` retain the fitted response grid and mean design.
`getREsd(fit; block = "diag_unit")` returns a response-by-unit matrix
in the sorted levels of the long model. Coefficients, likelihood,
observation count and fitted formula are available through their
ordinary calls. The default per-variance fit keeps its previous result.

## 3a. Decisions and Rejected Alternatives

The fitted mean design applies the actual coefficient vector when
centering the response. In a fit with a common slope, the delta
calculation varies that slope with the response-specific intercepts.
The ordinary grouped Gaussian fitter still estimates its observation
SD by default. This guide uses the fixed scale from the matched R
model.

## 4. Files Touched

The retained long entry is in `src/formula.jl`. The shared calculation
and retained result are in `src/r_api_re_sd.jl`. The two fixture runners
are `tools/r_oracle/random_effect_sd.R` and
`tools/r_oracle/random_effect_sd.jl`. The README, help, diagnostics,
extractor reference and parity guide describe the two layouts. The
Gaussian unit diagonal decision note records the retained design.

## 5. Checks Run

All 1,583 long checks, 2,580 wide checks and 62 Julia formula and
design regressions passed. The largest long-layout SD difference was
3.15e-8 across the two ranks and the common covariate fit. Pinned
and naming-candidate R fixtures matched byte for byte.

The guide's wide and long code ran in clean R and Julia processes.
Julia's PATH excluded R and Rscript. Each layout matched all 256 SDs
within 6.17e-7.

All 39 Julia documentation pages rendered. The check covered both
layouts, the updated help, the downloadable CSV and 25 navigation
targets. The unchanged 369-page R naming candidate passed its audit.

R oracle `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

Reverse the long rows before fitting and compare the returned grid
against pinned R after checking the response labels and the unit IDs.
An added covariate distinguishes the retained mean design from an
intercept-only approximation. A separate Julia comparison verifies
that retention leaves the likelihood and fitted parameters unchanged.

## 7a. Issue Ledger

The long-layout case adds coverage to an existing `getREsd` entry.
Separate pinned output checks add scoped cases for `screen_control`
and `screen_table`. Both deletion controls passed. There are 958
verified cases over 183 of 284 pinned keys.

## 8. Consistency Audit

The legacy positional call continues forwarding to `latent_score_sd`.
The long path admits only a complete response grid with a fixed,
positive observation SD. Existing per-variance formula and design
tests ran on the same candidate. The in-flight formula and grouped
profile changes were kept outside the local patch.

## 9. What Did Not Go Smoothly

The plain long fit did not retain the grid required for post-fit
uncertainty. The optional route retains the actual fitted design and
uses the existing optimizer. The report packs all fitted fixed
coefficients, including covariates.

Replaying the existing screen fixture against the new pin exposed
two changed design values. The original Julia fixture omitted the
intercept. Including it to match the R formula gave rank 4 of 6 in
both languages. The new focused R and Julia screen runners passed
163 checks. A scratch replay of all 19 cases with that intercept
matched all 15,172 assertions.

## 10. Known Residuals

The independent zero-axis fit is a separate R formula route.
At the pinned R solution the independent reconstruction matched
its 256 SDs within 4.61e-15. On a constant or nearly constant
response the pinned optimizer leaves a tiny fitted diagonal SD.
The exact likelihood optimum there is zero. Julia's matching fit
and handling of that boundary remain open. The ordinary R-spelled
screening formula, prefix handling and complete display still need
coverage. Grouped and other random-effect blocks and the full Julia
suites also remain open.

## 11. Team Learning

The model-derived design and row order must follow the retained fit
into the uncertainty calculation. A same-fit intercept-only check
cannot detect omission of a fitted slope.

Memory receipt: D-392 and the GLLVM route manifest.
Golden Set: both layouts, shuffled input, ranks one and two, a common
slope, old call forwarding and unavailable blocks.

## 12. Cross-Product Coverage

The checked long and wide calls cover the independent unit diagonal
on complete unweighted Gaussian fits.

`does NOT cover`

Additional grouped random-effect blocks, masked or weighted Gaussian
fits, the independent zero-axis fit, or interval coverage.
