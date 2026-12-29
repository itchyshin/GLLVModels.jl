# Training design on NB1, NB2 and Gamma JuliaCall fits

## 1. Goal

Check the ordinary training frame, fixed-effect matrix and fitted terms
for wide and long NB1, NB2 and Gamma fits returned by R's Julia engine.

## 2. Implemented

The explicit Julia bridge rule uses the shared training-data error for
all retained response-intercept fits. The default accessors continue to
read the measured training rows and fitted design.

## 3a. Decisions and Rejected Alternatives

The pinned R adapter saves the response matrix and mask for prediction,
but omits the top-level formula and data that these three S3 methods
need. Reconstructing a design from the saved mask would change the R
contract. Julia can report its own retained design directly.

## 4. Files Touched

The retained accessor methods, live R oracle, Julia training-frame
regressions, guides and parity inventory record this scope.

## 5. Checks Run

Pinned R and the response-naming build each returned six actual JuliaCall
fits, with 355 of 360 measured cells per fit. The 18 accessor records
are byte-identical. The 54 new Julia checks exercise the three accessors
on 18 retained fits. The 354 previous Julia checks compare native frame
rows, matrix values and terms with pinned R/TMB. The source reader
checks passed. The R pin check matched 297 source and package files and
the installed shared library.

## 6. Tests of the Tests

The R oracle inspects exact field names, checks the actual JuliaCall
package and source path, and checks the class and message of each
error. Julia verifies the specific training-data message. The old
family gate raised a different error. The measured rows in the fixture
include zeros and omit a unit with all three responses missing.

## 7a. Issue Ledger

Three scoped cases record the bridge accessors. DS70 remains open for
the other fitted families and classes. The nine externally assigned
API keys retain their owners. The ledger has 1,305 verified cases across
275 of 284 keys.

## 8. Consistency Audit

Rose approved the six bridge cases by checking the matching reports,
source hash and narrow scope. The three accessors use one existing rule validator. Both native formats
still use the same retained rows. The neighboring Poisson and binomial suites passed all 316 checks.

## 9. What Did Not Go Smoothly

The R Gamma probe uses the bridge's documented opt-in. Applying the
ordinary default in the probe would stop at family admission, before
there was a fitted object to inspect. The first neighboring Poisson run
used the earlier sorted fixture and failed the input-order assertion.
The replay uses the pinned permuted fixture that the test expects.

## 10. Known Residuals

This does NOT cover bare scalar fits, Beta, ordinal, alternate
binomial links, or mixed-family bridge training access. The naming library
uses a snapshot whose bridge, accessor and fitting files match the live R
source. The live formula-sugar changes for structured terms were outside
these intercept-only examples.

## 11. Team Learning

Use exact field access before comparing errors on real returned
objects. R prefix matching can report a similarly named field that
these methods never use.

## 12. Cross-Product Coverage

Both R builds test both layouts at rank one with retained missing
cells. Direct Julia checks also cover rank zero under both response
policies, and rank one under include.
The scope label `does NOT cover` applies to rank-zero and response-drop
fits returned through R JuliaCall.
