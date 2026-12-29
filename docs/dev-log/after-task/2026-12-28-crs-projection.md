# WGS84 coordinate helpers and the explicit gllvmTMB rule

## 1. Goal

Match the verified R zone inference and WGS84 UTM projection through
the ordinary Julia coordinate helpers. Check diagnostics, row alignment,
input column order and output units separately.

## 2. Implemented

With `rule=:gllvmtmb`, `get_crs` reports the inferred UTM zone and warns
when data span several zones or both hemispheres. The Julia helper
already used R's tie rule. The explicit `add_utm_columns` route appends
the named easting and northing, accepts the checked R unit strings and
EPSG label spelling, and preserves positions where both projected
coordinates are unavailable.

## 3a. Decisions and Rejected Alternatives

Reuse the sixth-order WGS84 kernel already merged on Julia main for
the explicit R rule. The default selects the prior Julia kernel and
its existing message behavior. The explicit route needs no new
projection dependency.

## 4. Files Touched

The public methods and their help live in `src/spde_mesh_r_api.jl`.
The paired CRS scripts call pinned R and ordinary Julia, and the
decision note identifies the merged kernel and the PROJ domain check.
The oracle accepts WGS84 input and WGS84 UTM destinations.

## 5. Checks Run

The pinned R library and the response-naming candidate generated
identical CRS, diagnostic and projection fixtures. Julia passed all
99 paired checks and 358 existing mesh and spatial checks. The largest
absolute projected-coordinate difference was 4.47e-8 m. Both candidate
R reference pages exist in the local site.
The local Julia site passed all 39 rendered pages and 25 navigation targets. The rendered help contains both coordinate bindings and the explicit gllvmTMB example.

R oracle 217a2e6b3408e050da44018af4387ef4a8a3dc96.
Julia branch codex/api-ledger-1226 at f2655ddc089f1619e3d5a03acbbef1c1f2571f16 plus local changes.
Pinned R used PROJ 9.9.0 and the Julia checks used Julia 1.13.5.

## 6. Tests of the Tests

Combine a zone tie with a hemisphere tie to check both warnings and
the selected code in one call. The antimeridian fixture includes the
same meridian represented by both minus 180 and plus 180. The remote
fixture puts finite and unavailable coordinates in the same table,
so the test detects dropped rows as well as wrong values.

## 7a. Issue Ledger

Two added scoped cases cover the coordinate helper exports. The
inventory has 1,143 scoped cases across 224 of 284 entries. The name
checker and the export and method deletion controls passed.

## 8. Consistency Audit

The paired comparisons check label order, unchanged source fields,
the units and both coordinates. Near the edge of the transform domain,
the test checks the unavailable mask before comparing finite values.
The native mesh suite covers the projected coordinates passed into an
SPDE model.

## 9. What Did Not Go Smoothly

The first paired run found that the swapped-column warning lacked the
backticks around the argument name. The final run matched the complete
message. The old near-zone series also differed from pinned R on far
meridians. Julia main already had the more accurate kernel.

## 10. Known Residuals

R supports arbitrary source and destination reference systems through
sf. Only WGS84 geographic input and WGS84 UTM output were verified
here. Full package and cross-platform gates remain in the goal.

## 11. Team Learning

Treat geographic admission, projection domain and table layout as
separate contracts. A projection can agree on finite values while
silently losing rows at its domain boundary.

Memory receipt: D-392.
Golden Set: hemisphere and zone ties, both UTM units, antimeridian and
poles, the far side of the selected meridian and retained unavailable rows.

## 12. Cross-Product Coverage

This result does NOT cover other datums, non-UTM destinations, inverse
projections or accuracy guarantees between the checked coordinates.
