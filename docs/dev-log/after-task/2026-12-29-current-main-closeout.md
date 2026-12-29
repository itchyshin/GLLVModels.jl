# Exact-main replay and final GLLVM verification inputs

## 1. Goal

Recheck the known numerical failures on current Julia main and on the
live parity source. Reconcile the final acceptance commands with the
existing package, reader and ownership receipts.

## 2. Implemented

Archived main at `cda579962960ad13296d4e0ce5565b499bdf3887` and
replayed the four mapped files. The live replay loads its own package
source using the same resolved dependency set. The final verification
handoff records the missing direct core command alongside the existing
sharded package sweep. Added the equivalent long response-metadata
formula to the existing wide guide.

## 3a. Decisions and Rejected Alternatives

Keep the baseline and live statuses as observed. Classify assertions
by file, expression and evaluated numbers. The current upstream
phylogenetic fixture has a separate receipt on the exact main source.

## 4. Files Touched

Updated the acceptance ledger and baseline receipt. Logs, source
manifests and the final verification handoff are under
`../gllvm-runtime/baseline-closeout-cda579962-1230/`.

## 5. Checks Run

Exact main returns 462 passes and seven failures. The current parity
candidate returns 460 passes and the same seven failures, with zero
test errors. Both results match the identical historical assertion
bodies. The affected upstream phylogenetic fixture passes 74 checks
on exact main. The live package manifest preserves all 3,067 input
hashes across its replay. The response-metadata reader example passes
nine exact Julia checks, with the same 96 measured cells and six
design columns in both pinned R builds. The standalone HTML preserves
all four code blocks.

## 6. Tests of the Tests

The script verifies the path of the loaded package. The failure
classifier keeps each assertion expression and its evaluated values.
Both gates that reject missing pinned R exports or S3 registrations
pass. The pin check matches all 297 archived inputs and the installed
shared library.

## 7a. Issue Ledger

There are 1,393 scoped cases on 275 of 284 pinned keys. The nine assigned
keys remain open. The final full package and both site checks await the
integrated revision.

## 8. Consistency Audit

Independent review matched all 56 changed package inputs to recorded
focused receipts. Its audit also matched 382 live R site inputs. The
closest complete Julia site was built from an earlier source set. The
prior runner covers sharded `Pkg.test()`. The project also requires the
separate direct core run, recorded in the final handoff.

## 9. What Did Not Go Smoothly

The first launcher used a shell-reserved variable name and stopped
before starting Julia. Renaming that variable let the same archived
source run as intended. The guide verifier now compares R design
values after aligning keys and dropping display row names.

## 10. Known Residuals

The upstream phylogenetic fixture exercises a fix outside the parity
revision. The regression classification is evidence for the four
mapped files. It is separate from full-suite and site acceptance.

## 11. Team Learning

A numerical failure should match its evaluated values on the exact
main and candidate revisions before being carried as a baseline case.

## 12. Cross-Product Coverage

The Julia replay covers four mapped files and an upstream fixture.
It does NOT cover a fresh full package run. The separate R check
verifies the runtime pin and inventory deletion controls.
