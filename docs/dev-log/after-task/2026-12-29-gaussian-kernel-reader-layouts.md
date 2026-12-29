# Named Gaussian kernel covariance and signal in both layouts

## 1. Goal

Show the same rank-two Gaussian kernel model in wide and long
data and report its covariance and phylogenetic signal.

## 2. Implemented

The paired guide now includes the direct long formula in both
packages and calls the same covariance and signal reports.
Long rows carry the original unit, grouping key and predictor.

## 3a. Decisions and Rejected Alternatives

Reuse the four-response fixture with a shared slope. The
grouping kernel and the covariance of fitted response loadings
are separate matrices. Swap two grouping labels and the corresponding rows and columns
of the provider on input. Check the fitted projection by key.

## 4. Files Touched

The examples are in `docs/src/gllvmtmb-parity.md`.
The executed blocks, reference tables and preview are in
`../gllvm-runtime/gaussian-kernel-reader-layouts-1230/`.

## 5. Checks Run

The pinned R and naming builds produced identical reference
tables. Within each R build the likelihood agrees across
layouts to 2.85e-13, and the covariance and fitted
`V_eta` agree to 9.58e-13. All 17 Julia assertions passed.
The Julia covariance matches across layouts and differs from
pinned R by at most 1.43e-6. The preview links to the exact
response download. The documented kernel formula reproduces
the supplied matrix to 4.44e-16.

## 6. Tests of the Tests

Check response labels on both covariance axes. A signal value
of one is expected for this model, so also compare the fitted
`V_eta` values and verify that they equal the covariance
diagonal. Reconstruct the provider covariance on the fitted
units using their original grouping labels.

## 7a. Issue Ledger

The guide adds evidence to DOC97 for two already covered
public reports. Nine assigned keys remain open.

## 8. Consistency Audit

Both formulas preserve the response intercepts, the common
slope and the named grouping source. The reader guide links
the signal calculation to both fits.

## 9. What Did Not Go Smoothly

The first test reversed the provider. The covariance has the
same numbers after a full reversal, so that control could miss
a label error. Swapping two nodes changes the numeric matrix
and makes the label test informative.

## 10. Known Residuals

The final integrated site builds remain pending.

## 11. Team Learning

A covariance provider is indexed by groups and the reported
loadings covariance is indexed by responses. Verifying both
axes is necessary even when the two square matrices use
similar names.

## 12. Cross-Product Coverage

This checks a single dense named Gaussian rank-two kernel with
complete measured responses. It does NOT cover confidence
intervals, missing responses or additional fitted kernels.
