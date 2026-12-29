# Exact conditional residuals for retained grouped responses

## 1. Goal

Match pinned R's conditional residual reports and Q–Q points for
ordinary retained NB1, NB2, Gamma and Beta models in wide and long data.

## 2. Implemented

The retained wrapper evaluates the fitted CDF on each measured row.
NB1 uses size equal to mean divided by dispersion, and NB2 uses
the fitted size of its response. Gamma uses fitted shape and
mean divided by shape as scale. Beta uses the two shapes determined
by the fitted mean and precision. Both count families draw within
the CDF interval. The continuous families use one CDF value.

## 3a. Decisions and Rejected Alternatives

The explicit exact-residual route shares a row reporter with
grouped binomial. Existing native residual matrices and
simulation ranks remain available. Incomplete rows are masked
after the response selection, before drawing from the CDF intervals.

## 4. Files Touched

The retained report and Q–Q methods are in
`src/r_api_count_missing.jl`. Paired scripts in `tools/r_oracle`
and the focused native test cover the four families. The guide
shows the same three Beta responses in both layouts.

## 5. Checks Run

Pinned native R at `217a2e6b3408e050da44018af4387ef4a8a3dc96`
and the R response-naming build returned 32 identical reference
tables. All 408 Julia paired, 28 native and 49 neighboring
assertions passed. Each family fits both layouts under include
and drop. The largest fitted CDF gap was 1.06e-6.
The render and guide execution used the same three responses
and 179 measured outcomes in both layouts. The 120 displayed
residual rows matched within 2.69e-7.

## 6. Tests of the Tests

The R verifier evaluates the family distribution independently
at each fitted row. Julia checks both bounds, the response keys,
retained masks, seed preservation and actual Q–Q plot points.
The native continuous check confirms that an exact Gamma or Beta
CDF consumes no random draw.

## 7a. Issue Ledger

TF20 records the checked families and fit classes. Five cases
bring the ledger to 1,382 cases across 275 pinned keys.

## 8. Consistency Audit

The exact report uses the fitted response-specific dispersion and
conditional modes. Include retains the unmeasured rows and plots
only available samples. Drop returns measured rows. The focused
review accepts the checked routes. The integrated audit is pending.

## 9. What Did Not Go Smoothly

The rank-one NB2 reference fixture failed the fit convergence check,
so the retained NB2 parity test uses rank zero. The first standalone
guide replay mixed three wide responses with five long responses.
The checked guide fits the same selected responses in both layouts.

## 10. Known Residuals

This report does NOT cover a paired rank-one NB2 fixture, other
adapters, or the final integrated package run.

## 11. Team Learning

Check both CDF endpoints before comparing a randomized residual
or plot. A shape or size error can survive a superficial comparison
of fitted means.

## 12. Cross-Product Coverage

The ordinary Julia reports are checked against native R/TMB in both
runtime builds. This report does NOT cover R JuliaCall or marginal
simulated diagnostics.
