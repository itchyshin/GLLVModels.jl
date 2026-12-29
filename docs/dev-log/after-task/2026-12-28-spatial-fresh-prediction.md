# Fresh spatial predictions on a supplied mesh

## 1. Goal

Match pinned gllvmTMB point predictions at new coordinates through ordinary
Julia predict on the three checked standalone Gaussian spatial formulas.

## 2. Implemented

The Julia result retains the mesh coordinate names. A new-data table supplies
the fitted response-label column and, for conditional estimates, the original
coordinate columns. The model projects its fitted field at those locations.
The result carries the input columns in their original order and replaces an
input estimate with the calculated estimate.

## 3a. Decisions and Rejected Alternatives

Coordinates control projection. A known unit label can specify a different
coordinate, and different labels at the same coordinate give the same field
for the same response. The ordinary Julia prediction path uses a zero field
outside the mesh with a warning. The native matrix projector keeps its existing
snap and refusal rules. Fixed-effect-only requests bypass the projector,
including its coordinate warnings.

## 4. Files Touched

The ordinary Julia spatial fit adapter, the shared projector implementation,
the paired spatial tests and the Julia spatial guide. The R naming candidate
changes the corresponding article. The R implementation and frozen runtime
stay at the original pin.

## 5. Checks Run

Both R runtimes checked six complete Gaussian fits across the three spatial
modes and both fitting layouts. The expanded Julia suites passed 232
assertions, including the retained large-mean checks. Another 78 native
mesh, post-fit and projector validations passed. The exact clean tutorial
point predictions differ at most 1.05e-6.

The rebuilt Julia site passed 39 rendered pages and 25 navigation checks.
The rebuilt 369-page pkgdown site shows the new spatial guidance. Both
rendered tutorials contain the verified prediction calls.

R pin 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia base f2655ddc089f1619e3d5a03acbbef1c1f2571f16.

## 6. Tests of the Tests

The projection fixture includes a training location, a new interior coordinate,
a far outside coordinate and repeated coordinates under different unit labels.
An input estimate is deliberately wrong. The comparison checks keyed rows,
fixed-effect equivalence for the outside point, the two distinct warnings and a
fresh standard-error refusal. The native projector validation still snaps an
eligible nearby point and refuses a distant point.

## 7a. Issue Ledger

The predict method for gllvmTMB_multi gained a scoped fresh-data comparison.
The inventory has 1,113 verified cases on 220 of 284 keys. The coverage count
is unchanged because the earlier training prediction already used this key.

## 8. Consistency Audit

The same R fitted coordinates anchor an uncertainty pilot. A dense Gaussian
calculation matches R's fixed-effect observed-information covariance within
9.2e-10. A sparse replay agrees within 4.9e-8. Simply holding the covariance
parameters fixed misses entries by as much as 1.9e-4. R reports the same fixed-effect-based training standard errors for both point
conditioning choices. At independently fitted Julia coordinates, the sparse
fixed-effect block differs from dense observed information by at most 3.1e-8.
The independently fitted R and Julia blocks differ by at most 7.2e-7. The
independent spatial fit has a very weak curvature direction, so the
fixed-effect agreement says little about uncertainty in that direction.

## 9. What Did Not Go Smoothly

The first paired script took the R label column from fit metadata, which
did not identify every fixed-effect formula's response label. The two frozen
naming paths now receive the aligned label values for both known spellings.
The reader example uses the preferred response column.

## 10. Known Residuals

Training prediction uncertainty and spatial inference still need ordinary API
tests at independently selected Julia fits. Both checked interfaces refuse
fresh prediction standard errors. Estimated attenuation, augmented spatial
effects, missing training data, and non-Gaussian spatial prediction are open.

## 11. Team Learning

Check coordinate order and response keys before comparing a spatial field.
For uncertainty, distinguish conditional predictor means and the observed
information of the estimated fixed coefficients.

Memory receipt: D-392.
Golden Set: six complete spatial fits, shared triangular mesh, measured and
new coordinates, original row order, missing coordinates, outside projection,
and explicit fixed-only predictions.

## 12. Cross-Product Coverage

Complete standalone Gaussian training panels and a labelled mesh, with fixed
rho = 1. This does NOT cover augmented spatial formulas, estimated
attenuation, fitted standard-error parity, or unrestricted prediction.
