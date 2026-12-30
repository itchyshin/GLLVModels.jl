# Draw the fitted spatial range for #2110

## 1. Goal

Continue the existing #2110 helpers so both public calls draw the
fitted isotropic spatial range.

## 2. Implemented

Both calls display an SVG with equal coordinate scales and zero guides.
`plot_anisotropy` can return the 361 geometry rows explicitly.
`plot_anisotropy2` keeps the range, kappa and identity matrix on the
figure and rejects a logical value for its numeric model selector.

## 3a. Decisions and Rejected Alternatives

Reuse the held draft's vertices and the pinned R definition of the
range. The Julia figure draws the same practical range in both modes.
The native formula object supplies the coordinate labels it retained.

## 4. Files Touched

The anisotropy source, owner fixture, public SVG checks, paired
comparison and spatial guide now travel with the local candidate.

## 5. Checks Run

All 74 Julia checks passed. Four rasterized SVGs show the two spatial
fits in both styles. The maximum normalized vertex difference from
pinned R was 3.67e-15. The independently fitted ranges differed by
2.78e-7 and 8.34e-6. Both R reference builds gave the same comparison.

The fitted-range label and value now sit alongside a square plotting
panel. The improved layout also passed all 74 checks, including the
pinned coordinate comparison.

## 6. Tests of the Tests

The SVG comparator reads the displayed pixel geometry and verifies
equal units in both directions, the two zero guides and the fitted
mesh labels. It checks each fitted radius separately.

## 7a. Issue Ledger

The two anisotropy keys now have tested local drawing coverage.
The remote #2110 decision stays separate. No remote ref moved.

## 8. Consistency Audit

Both the ordinary wide and long spatial formula fits draw with their
stored coordinate names. The circle caption names the fitted isotropic
assumption and the practical range.

## 9. What Did Not Go Smoothly

The first replay used a plotting environment without the owner test's
JSON parser. The final check used the package environment with those
test dependencies on Julia's load path.

## 10. Known Residuals

The three slope and nested-profile keys still need their local
integration. Both sites and the mandatory integrated suites are queued.

## 11. Team Learning

Compare the physical shape and the fitted radius separately. Equal
coordinate units are essential to interpreting the fitted circle.

## 12. Cross-Product Coverage

This covers rank-one latent and independent Gaussian spatial fields
on the checked mesh. It does NOT cover directional anisotropy or
spatiotemporal fits.
