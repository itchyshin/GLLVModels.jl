# Released GLLVM migration checks

## 1. Goal

Verify the existing compatibility calls against the current parity
candidate before the final integrated run.

## 2. Implemented

The migration ledger now records a replay of all seven Julia forwarding
methods from v0.3.0 and the Gaussian `scalar(...)` formula. The package
implementation and public API stayed the same.

## 3a. Decisions and Rejected Alternatives

The released forwarding signatures are defined by the v0.3.0 archive.
The one-fit comparison methods and raw or attached-report methods retain
their documented dispatch. The specialized matrix fitters remain public
where their models or controls require those entry points.

## 4. Files Touched

Updated the public workflow status, G5, the check log and the
project snapshot. The replay scripts and logs are in
`../gllvm-runtime/released-forwarders-final-1229/`.

## 5. Checks Run

Julia passed 28 assertions with deprecation warnings enabled. A runtime
comparison loaded the exact released source and the active candidate.
All 502 released exports remain available among the current 619 exports.
Both pinned R builds used the same 256 measured outcomes and returned
identical likelihoods, coefficients and predictions for the old and new
Gaussian formulas within each build. The first legacy call warned once.
The reader landing contract and 27 source files passed.

## 6. Tests of the Tests

Counting exported names from the loaded module verifies the package
actually used. The forwarding tests check warnings and returned values.
The profile test compares the complete curve dictionary and runs a
direct single-target curve. The R migration uses a fresh session for
each build and checks that the second old call gives no repeat warning.

## 7a. Issue Ledger

G5 is verified for the released signatures superseded in this candidate.
The nine keys assigned to other work retain their current dispositions.

## 8. Consistency Audit

The diagnostics, SE and profile documentation names the corresponding
replacement for each released forwarding signature. The Gaussian
example gives `indep(..., common = true)` in Julia and
`indep(..., common = TRUE)` in R. Tested compatibility remains in both.

## 9. What Did Not Go Smoothly

The first scratch extraction stopped one line before the profile test
ended. Adding the missing line allowed the exact test block to run.
The repository test files needed no edits.

## 10. Known Residuals

The final package, paired tutorials and both documentation sites still
need verification on one integrated revision. The migration checks do
not establish parity for the nine assigned keys or for methods outside
the tested migration signatures.

## 11. Team Learning

Read the export set from the loaded release and candidate, then test
deprecated signatures individually. A retained export can still have
changed dispatch.

## 12. Cross-Product Coverage

The Gaussian alias check uses pinned native gllvmTMB and the local
response-naming build. The Julia forwarders are release migrations
within GLLVModels. This replay does NOT cover the R JuliaCall bridge.
