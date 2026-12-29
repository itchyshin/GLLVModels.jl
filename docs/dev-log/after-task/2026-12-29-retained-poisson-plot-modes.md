# Retained Poisson predictive checks

## 1. Goal

Verify the ordinary predictive plots on masked Poisson fits with
one latent axis and a separate intercept for each response. Check
wide and long formulas and a weighted wide fit.

## 2. Implemented

Retained Poisson fits support exact and simulation-rank Q–Q plots,
rootograms, grouped summaries and density overlays. The wide
formula accepts a weight per input unit. The measured zero-weight
counts are visible in the plots, as they are in pinned R.

## 3a. Decisions and Rejected Alternatives

Use the conditional fitted means for exact quantile residuals. The
simulation plots draw on the full retained row grid before selecting
responses, so selecting one response preserves its seeded draws.
Grouped statistics and rootograms use measured counts. The density
table retains missing positions and the density curves omit them.

The marginal comparison uses the fitted R unit levels and the
orientation of its loading column. These are arguments to the
seeded simulation. Neither changes the fitted covariance.

## 4. Files Touched

The ordinary quoted fit accepts weights in `src/r_api.jl`. Retained
prediction and plot dispatch live in `src/r_api_count_missing.jl`.
`src/r_api_diagnostics.jl` shares the Poisson CDF calculation with the
existing native report. The paired recipes are in the parity guide
and `tools/r_oracle/retained_poisson_plot_modes.{R,jl}`.

## 5. Checks Run

The pinned and response-naming R runtimes produced 37 identical TSV
tables. The cases include both response policies on each layout and
one weighted wide fit. They compare count frequencies, grouped mean,
median and zero fraction, density rows and layer coordinates, and
exact and simulation-rank Q–Q rows. The two rendered density plots
were inspected. The final Julia replay passed 484 checks, and the
existing native Poisson suite passed 59 checks. The neighboring
Q–Q suite passed 2,854 assertions. The copied guide
examples match three grouped rows and 3,120 density rows from the
same wide and long fixtures.

## 6. Tests of the Tests

The first replay failed on the marginal grouped quantiles before
unit order and loading sign were supplied. It also failed on the
weighted Q–Q prediction before the ordinary retained method used
the fitted weighted modes. The weighted fixture has measured
zero-weight rows and missing outcomes. Their separate masks expose
an implementation that drops both.

## 7a. Issue Ledger

Four scoped cases bring the ledger to 1,324 cases across 275 of 284
pinned keys. Both inventory deletion controls pass. The nine keys
with existing owners retain those assignments.

## 8. Consistency Audit

Julia reuses the existing Q–Q, rootogram, grouped and density
renderers. Rose approved the checked plot modes. The weighted fixture checks that ordinary likelihood and
Wald covariance refuse nonunit weights. Pinned R and Julia density
plots use their own visual styles and agree on the checked curves.

## 9. What Did Not Go Smoothly

The first weighted Q–Q call went through the adapter for unweighted
R Julia-engine reports. Ordinary retained prediction now invokes the
native weighted mode solve. The marginal fixture now exports its
fitted levels and loadings so the seed comparison can align them.

## 10. Known Residuals

This report does NOT cover weighted long fits, retained offset
fits, AGHQ diagnostics or the integrated final package run. Pinned R
also validates unused plot arguments before dispatch. The Julia
plot modes continue to validate the arguments they use.

## 11. Team Learning

Seeded marginal comparisons need the fitted mapping from random
draws to unit labels and latent axes. Conditional CDF checks also
need the correct fits on the same row grid, even when count and
simulation summaries already agree.

## 12. Cross-Product Coverage

The paired oracles exercise pinned native `gllvmTMB` and the
companion response-naming build. This report does NOT cover
DRModels or the R JuliaCall route for weighted Poisson fits.
