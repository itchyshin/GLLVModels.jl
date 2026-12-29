# Multinomial predictive plots

## 1. Goal

Draw the checked predictive figures through ordinary Julia
`predictive_check(fit)` for fixed-effect multinomial formula models.

## 2. Implemented

The simulation-rank Q–Q plot draws one panel per selected contrast.
Each panel has its residual points and quartile reference line.
Grouped plots show the observed statistic, simulated median and central
interval. The density plot draws the observed and pooled simulated
indicator distributions. A count rootogram refuses categorical outcomes.

## 3a. Decisions and Rejected Alternatives

The default exact quantile report has no ordered-category CDF. Julia
reports this limitation when the figure is requested and names the
explicit simulation-rank option. Pinned R constructs a figure object
and then fails when ggplot2 builds its empty point layer.
The numeric diagnostic report remains available in both packages.

The multinomial methods reuse the Julia renderers for existing model
classes. They preserve the contrast row IDs, remove unmeasured
indicators from plotted statistics, and label the omission count in
contrast rows.

## 4. Files Touched

The formula method and metadata selection are in `src/r_api_multinomial.jl`.
The shared renderers are in `src/r_api_diagnostics.jl` and
`src/r_api_isdm_predictive.jl`. The paired oracles are
`tools/r_oracle/multinomial_predictive.R` and `.jl`. The guide, API page
and README describe the ordinary Julia calls. The simulation stream
decision records the pinned plot contract and both exact-Q–Q outcomes.

## 5. Checks Run

The final 640 paired assertions passed. Both R builds produced
identical reference files. The 304 contrast residual, 90 integrated
predictive and 65 native matrix regressions also passed. The exact
guide scripts ran and produced an R PNG and a Julia SVG, with matching
contrast rank tables. Julia ran with R absent from PATH.
The Julia Q–Q, grouped and density figures were visually inspected.

The local Julia site rendered 39 pages. Its navigation audit verified 25
linked pages. The rendered guide includes both predictive-check examples. The
unchanged local R naming-candidate site passed its source and page
audit across 369 rendered pages.

R oracle `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
Julia base `f2655ddc089f1619e3d5a03acbbef1c1f2571f16`.

## 6. Tests of the Tests

Reverse the two observed category levels while keeping the same
baseline. R orders the facets by label even when the contrast IDs
are in the opposite order. The fixtures compare each panel to its
own Q–Q coordinates and reference line. Mixed observation weights
and a retained unmeasured outcome distinguish the masks from zero
indicators. Grouped counts compare both label and numeric-ID grouping.

## 7a. Issue Ledger

Four scoped cases cover Q–Q, grouped and density figures and the
count-rootogram refusal. The inventory has 920 cases across 175 of
284 pinned keys. Both deletion controls passed. The Julia exact
Q–Q refusal is documented as a difference in error timing.

## 8. Consistency Audit

Julia's Q–Q samples, theoretical quantiles and reference-line
coefficients agree with pinned R. Grouped observed and simulated
summaries and density values agree within their tested numerical
limits. The checked figures draw point, interval and density marks.
A zero likelihood weight leaves a measured outcome in the diagnostic.
The response mask identifies unmeasured contrast rows.

## 9. What Did Not Go Smoothly

The first rendered Q–Q caption called the omitted rows responses.
One retained unmeasured outcome contributed two missing contrast rows.
The caption now names the actual unit of the count.

## 10. Known Residuals

The verified plots cover the checked fixed-effect multinomial models.
The exact Q–Q rendering difference remains visible. The next R probe
matched long and wide call results for ordered and unordered missing
predictors. That formula route remains open in ordinary Julia.

## 11. Team Learning

Check the geometric layers and the reported row data separately. An
exact Q–Q plot object with complete metadata may still have no finite
values to draw.

Memory receipt: D-392 and the ordinary Julia workflow decision.
Golden Set: two contrast panels, weighted and unweighted fits, both
response policies and swapped factor order.

## 12. Cross-Product Coverage

The tests exercise the three predictive plots and the rootogram
refusal on the checked multinomial formula slice.

`does NOT cover`

Latent multinomial plots, general plot parity or diagnostic calibration.
