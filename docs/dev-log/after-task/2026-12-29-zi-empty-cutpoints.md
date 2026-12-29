# Empty cutpoint tables for zero-inflated count fits

## 1. Goal

Use the same cutpoint report call on ordinary zero-inflated fits that
return no ordinal cutpoints.

## 2. Implemented

Julia's `extract_cutpoints(fit; format = :r)` returns the five
typed empty columns on zero-inflated Poisson, NB2 and grouped
binomial fits. The guide shows the call on the fitted long model.

## 3a. Decisions and Rejected Alternatives

The explicit R report uses the existing empty table. The native
call still has no cutpoint method for these families. Quiet and
default requests return the same report without a message.

## 4. Files Touched

The accessor is in `src/r_api_fit_display.jl`. The paired
zero-inflated guide and post-fit reference show its use. The
replay and package regression check the new call.

## 5. Checks Run

Both R libraries returned the five typed empty columns on all six
fits for both quiet settings. The 19 training-report files matched
byte for byte. The guide rendered both language calls. Julia passed
172 paired guide assertions, seven package assertions and 102
adjacent Gaussian and Poisson assertions.

## 6. Tests of the Tests

Both R libraries check the column names and storage types on each fit.
The Julia test checks those five empty columns and exercises both quiet
settings. It also checks the native call and a misspelled format.

## 7a. Issue Ledger

This adds a scoped case to the cutpoint accessor. The nine assigned
API keys remain open. The broader cutpoint gate still has unchecked
fit classes.

## 8. Consistency Audit

No standard errors are calculated. These count families have no
ordinal thresholds, regardless of whether the data are wide or long.

## 9. What Did Not Go Smoothly

The adjacent Gaussian and Poisson regression expected the fitter to
reject explicit unit weights on a retained Poisson formula. The
existing fit route already normalizes unit weights to the unweighted
fit. The corrected regression compares the likelihood and checks the
empty report from both fits.

## 10. Known Residuals

The final integrated sites and package checks still require the
frozen revisions.

## 11. Team Learning

An empty table also has a schema. Checking its column types makes
the result safe to combine with nonempty ordinal reports.

## 12. Cross-Product Coverage

This checks Poisson, NB2 and grouped binomial zero-inflated fits
in wide and long data. It does NOT cover other fitted classes or
change how ordinal thresholds are estimated.
