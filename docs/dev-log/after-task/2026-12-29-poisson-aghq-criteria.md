# Measured counts for Poisson quadrature fits

## 1. Goal

Retrieve the count and residual degrees of freedom from the ordinary
Poisson fit that used adaptive quadrature and compute BIC from that count.

## 2. Implemented

`nobs(fit)` counts the saved quadrature mask and `bic(fit)` uses that
count. The existing `dof_residual(fit)` now uses the same measured rows.

## 3a. Decisions and Rejected Alternatives

Retained prediction rows include unobserved cells. Count the measured
cells from the fitted mask, including measured zeros. The existing
Laplace and nonunit likelihood-weight behavior remains in place.

## 4. Files Touched

The count and BIC methods are in `src/postfit.jl`. The post-fit guide,
README, ledger and paired oracle record how to use them.

## 5. Checks Run

Both pinned R builds returned byte-identical reports. Julia passed
16 paired checks and seven existing weighted and unweighted Laplace
checks. The largest likelihood gap was 3.12e-10. The complete fit
measures 165 responses; the masked fit measures 160 out of 165 retained
positions. Their residual degrees of freedom are 159 and 154. The
paired post-fit guide rendered with both language examples.

## 6. Tests of the Tests

Before the change, both fitted models refused the one-argument count,
residual count and BIC calls. The masked case leaves one entire unit
unmeasured and two other response cells missing. R's reported count is
also checked directly against the original input.

## 7a. Issue Ledger

This expands the fitted-class evidence for the count and criteria rows.
The existing nested quadrature profile draft remains a separate item.

## 8. Consistency Audit

The explicit Julia data and count arguments agree with the fitted-only
calls. Both languages count six fitted parameters on each fixture.
The weighted Laplace check exercises the established refusal.

## 9. What Did Not Go Smoothly

The fit already kept its observation mask, while the generic one-argument
methods treated it as unavailable. The fit report positions and measured
rows differ when an outcome is missing.

## 10. Known Residuals

The final package run and both sites require closure of the nine assigned
API keys.

## 11. Team Learning

Check BIC against the fitted measurement mask and the parameter count
independently. The dimensions of a retained predictor array are insufficient.

## 12. Cross-Product Coverage

This covers rank-one Poisson adaptive quadrature with complete and masked
responses. It does NOT cover nested quadrature or new weighted fits.
