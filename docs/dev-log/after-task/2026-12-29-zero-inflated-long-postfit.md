# Zero-inflated binomial post-fit reports from long data

## 1. Goal

Extend the grouped binomial prediction and diagnostic guide
to the existing long zero-inflated fit.

## 2. Implemented

The guide now shows training and fresh predictions, randomized
quantile residuals, seeded conditional counts and simulation ranks
for the long fit. Julia now retains the complete named training
grid from ordinary long zero-inflated formulas so fresh
predictions can reuse the fitted unit labels.

## 3a. Decisions and Rejected Alternatives

Keep the same binomial data and seeds. In Julia, map the original
long order to the response-by-unit matrix before selecting response
b or drawing. The fresh predictions take their keys from new data.

## 4. Files Touched

The formula interface reuses the named training grid used by
wide fits. Public help, README, paired examples and the prediction
oracle test were updated. The clean
scripts, paired outputs and standalone preview are in
`../gllvm-runtime/zi-long-predict-1230/`.

## 5. Checks Run

Both R builds produce identical tables. Within R, the layout
difference is at most 6.07e-14 for keyed training probabilities
and 2.26e-14 for fresh predictions. The paired check uses 360
training positions, three fresh rows, 120 selected residuals,
1,080 simulated values and 120 selected rank residuals. All 16
Julia guide checks passed. Seeded draws and ranks match pinned R
exactly for counts and within 1e-13 for ranks. Another 1,038
paired prediction, residual and simulation assertions passed.

## 6. Tests of the Tests

Check the predicted row keys and order before comparing numerical
fields. Verify the selected response's original row positions and
observed counts. Match the seeded simulation matrix entry by entry.

## 7a. Issue Ledger

The examples advance DOC97. The nine assigned API keys remain open.

## 8. Consistency Audit

The comparison uses both conditional and fixed probabilities.
The fresh grid includes one unseen unit and retains request order.
With an explicit response matrix and no names, a Julia long fit
keeps its positional residual labels.

## 9. What Did Not Go Smoothly

An older installed naming build did not contain the wide
response alias. Repeating the exact reader call with the
existing naming build that contains the alias resolved the
failure. The pinned R test still uses its original wide label.
The initial Julia run also confirmed that the ordinary long fit
previously lacked the label metadata for fresh predictions.

## 10. Known Residuals

The final integrated website checks remain pending.

## 11. Team Learning

Check the installed R namespace when testing a new public name.
A source checkout can contain behavior absent from an older
installed library.

## 12. Cross-Product Coverage

This covers ordinary long grouped zero-inflated binomial
post-fit reports on the original fixture. It does NOT cover
new marginal simulation routes or the final site builds.
