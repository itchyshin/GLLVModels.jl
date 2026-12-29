# Exact residuals for Gaussian relationship fits

## 1. Goal

Verify the ordinary relationship-fit residual table and Q–Q plot against the
pinned native R calls on wide and long Gaussian data.

## 2. Implemented

The ordinary Julia residual method reports conditional training residuals
on the normal and uniform scales. The Q–Q method uses the same residuals
and groups them by response.

## 3a. Decisions and Rejected Alternatives

Use the fitted conditional mean and observation SD. Reuse the Gaussian CDF
report and normal quantile plot so row and status conventions follow the
existing Gaussian methods. A Gaussian CDF has no random interval.

## 4. Files Touched

Updated the diagnostic dispatch, paired oracle scripts, structured
prediction guide, parity inventory, DOC evidence and check log.

## 5. Checks Run

Pinned R and the naming build produced 24 byte-identical tables covering
four model structures in both layouts. All 440 Julia assertions passed.
The largest paired normal residual gap was 4.30e-8. The copied guide
returned the same 128 selected row positions with maximum differences
of 2.94e-6 for normal residuals and 1.12e-6 for uniform residuals. Both
Q–Q figures rendered. The source reader check and standalone HTML audit passed.

## 6. Tests of the Tests

The reference checks the standardized observed-minus-fitted residual and
the normal CDF directly. The paired checker verifies original row
positions separately from measured outcomes and compares sorted Q–Q
points to the ggplot layer on the same selected responses.

## 7a. Issue Ledger

This slice expands evidence for the ordinary residual, predictive plot
and diagnostic-table keys on Gaussian relationship fits. The ledger
now has 1,355 verified cases on 275 of 284 API keys.

## 8. Consistency Audit

Both scripts preserve response identifiers when selecting rows. The
reported `.row` keeps its position in the training table. For exact
residuals the simulation controls have no effect.

## 9. What Did Not Go Smoothly

The first Julia replay used an unqualified random-number helper.
The replay now calls the helper from Random explicitly. The R guide
uses the base SVG device, which is available in the pinned environment.

## 10. Known Residuals

Simulation-rank diagnostics for this fitted class and the final integrated
acceptance checks remain open.

## 11. Team Learning

Compare the plotted points after response selection. A whole-table
residual comparison cannot catch a wrong facet or rearranged plotting
positions.

## 12. Cross-Product Coverage

The checks cover native R and ordinary Julia on complete unpenalized
Gaussian relationship fits. This replay does NOT cover R JuliaCall,
masked fits, or interval calibration.
