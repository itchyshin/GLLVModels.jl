# Plot the fitted phylogenetic diagonal share

## 1. Goal

Draw the ordinary Julia phylogenetic profile and verify its visible
coordinates against the pinned R plot.

## 2. Implemented

`GLLVModels.plot(curve)` draws a sampled likelihood-ratio curve, fitted
share, cutoff, and available refitted bounds. A multi-target plot gives
each target its own x scale and uses a common y scale. The original
`profile_phylo_signal` calculation and return value are unchanged.

## 3a. Decisions and Rejected Alternatives

Use the stored refitted endpoints for both interval lines. The
checked right endpoint lies beyond the sampled grid in both engines.
An unavailable endpoint does not suppress a panel or its other
endpoint. Julia uses the same self-contained SVG renderer as the
existing loading and known-scale profile figures.

## 4. Files Touched

The plot method lives in `src/r_api_phylo_signal_profile.jl`.
The shared profile renderer accepts a coordinate label and optional
plotting margins and dashes. Both oracle scripts check the plotted
data. The paired guide, inference help and API reference show the
public call.

## 5. Checks Run

All 60 focused and 797 neighboring checks passed. The clean Julia and R guide snippets both rendered their fitted curves, and the local Julia site passed 39 pages and 25 navigation targets. The existing local R reference was verified.

Pinned R at 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Local Julia branch codex/api-ledger-1226 at
f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus lane edits.

## 6. Tests of the Tests

Key interval rows by target before comparing displayed panels.
Check retained endpoints outside the sampled grid and one missing
upper endpoint in a two-panel plot. The rendered SVG coordinates
are measured separately from the plotted numbers. A missing interior
deviance divides its curve into two segments.

## 7a. Issue Ledger

There are 1,203 scoped cases on 261 of 284 pinned keys. Two cases
exercise R's profile-derived plot method. The export and method
deletion controls passed.

## 8. Consistency Audit

The pinned and response-naming R builds produced identical numerical
fixtures. The clean Julia and R guides fitted the wide and long data
and rendered their figures. The estimate, cutoff, and model-specific
intervals appear in the plots. The clean R guide emits its fitted
boundary warning during the likelihood comparison. The focused
pinned R fit uses the checked optimizer controls and passes its
health check. The plotted upper endpoints in the guide differ by
0.00411 as the engines use different profile procedures.

## 9. What Did Not Go Smoothly

The first cross-check assumed ggplot layer row order was panel order.
The fixture now keys the lower bounds by target. The numerical
threshold applies to each deviance value. A preview showed a bound
merging with the axis line. The final SVG gives the panel x margin
and draws the bounds dashed.

## 10. Known Residuals

The checked public producer is the Gaussian diagonal phylogenetic
share. The tests do not certify interval coverage. Full package
gates remain open.

## 11. Team Learning

An interval line can fall outside all sampled profile points.
Validate the endpoint and the visible mark separately.

Memory receipt: D-392, D-394 and the local GLLVM AGENT_LOG entry.
Golden Set: paired fitted curve, disabled interval, bounds beyond
the grid, missing upper endpoint and separated curve segments.

## 12. Cross-Product Coverage

The gate label `does NOT cover` applies to interval coverage,
held plot routes, and DRM.
