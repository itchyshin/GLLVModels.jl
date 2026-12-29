# Revalidation after the frozen package run

## 1. Goal

Reconcile the current package and site inputs with the last complete
local snapshots and verify the numerical changes together.

## 2. Implemented

Indexed the source hashes of all later package changes against existing
targeted receipts. Reran the recent Gaussian and NB2 fits, Gaussian
relationship simulations and diagnostics, and the profile forwarding
check together on the current source. Added an executable classification
of the archived package failures against exact main.

## 3a. Decisions and Rejected Alternatives

Keep the integrated package and two site checks for the final revision.
Use exact assertion expressions and printed values to separate historical
failures from a different failure in the same file.

## 4. Files Touched

Updated the acceptance ledger and engineering receipt. The live source
manifests, targeted test logs and comparison scripts are in
`../gllvm-runtime/integrated-deltas-1229/`.

## 5. Checks Run

All 908 targeted Julia assertions passed. The package input manifest
matches before and after that run. Compared with the 3,047-input frozen
package sweep, 35 inputs changed and 12 were added. All 47 have exact
targeted receipts. The R candidate matches 381 of the 382 inputs from
its last pkgdown build. The changed GBIF article has a verified standalone
render on its current source.

## 6. Tests of the Tests

Both inventory deletion controls passed. The failure classifier matches
all seven exact main assertion bodies and identifies the separate archived
ridge regression. Changing one printed GP1 likelihood in the recorded
replay makes the classifier flag that assertion as outside the baseline.

## 7a. Issue Ledger

The pinned inventory has 1,361 scoped cases across 275 of 284 keys.
The nine remaining keys keep their existing owners. The previously
archived ridge regression has a separate focused repair receipt.

## 8. Consistency Audit

Two pinned R replays on the same 400 Poisson measurements matched after
replacing exposure, reordering rows, repeating a key, and adding an
unseen unit. The unseen unit receives the population prediction.
Four Julia checks reproduced the current offset refusals in retained wide
and long fits. The existing Julia matrix route has a separate passing
exposure comparison.

## 9. What Did Not Go Smoothly

The preceding full package run recorded eight failures. Seven match
the local and remote main revision `44c8331c2` exactly. Its other failure
was the ridge regression. The targeted reruns here exercise recent
changes on the current source.

## 10. Known Residuals

The nine assigned keys and broader class coverage gates remain open.
The final package run and the two final sites still require a frozen
integrated revision. The retained Poisson offset route is a separate
open class in the prediction inventory.

## 11. Team Learning

Compare the values printed by a failed assertion along with its
expression. The same test name and expression can hide a new numerical
failure.

## 12. Cross-Product Coverage

This checkpoint covers the listed Julia test surfaces and source
relations for the R naming candidate. It does NOT cover a fresh
package-wide R parity sweep or final site rendering.
