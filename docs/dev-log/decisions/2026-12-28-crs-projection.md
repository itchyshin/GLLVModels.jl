# WGS84 UTM projection for the explicit gllvmTMB rule

The public `get_crs` and `add_utm_columns` helpers use the established
Julia behavior when callers omit `rule`. The explicit `rule=:gllvmtmb`
adds the pinned R diagnostics, column order, and WGS84 UTM projection.
The input convention is longitude followed by latitude. Tied zone
counts choose the smaller zone. A tied hemisphere count chooses south.
The pinned coordinate helper is in `R/crs.R` at
`217a2e6b3408e050da44018af4387ef4a8a3dc96`.

The sixth-order Krüger series comes from the existing Julia kernel merged
in #1959 at `c03151a604050a46b4443821f6e788e0f6159e51`. The explicit
rule retains the existing Julia portability without adding a projection
library dependency. It reduces longitude differences across the
antimeridian. The normalized easting limit is checked after the series
correction. Pinned sf returns `NaN` for both output axes when the
projection is unavailable, so the explicit rule keeps the source row and
marks both projected coordinates. [Julia kernel #1959](https://github.com/itchyshin/GLLVModels.jl/pull/1959) · [PROJ 9.9.0 transverse Mercator transform](https://github.com/OSGeo/PROJ/blob/9.9.0/src/projections/tmerc.cpp#L348-L355)

This covers WGS84 geographic input and WGS84 UTM destinations
EPSG:32601–32660 and EPSG:32701–32760. R also accepts other
reference systems through sf. Those routes still need a separate
contract. The fixtures exercise zone and hemisphere ties, different
units, a reversed coordinate naming warning, antimeridian and pole
coordinates, and the far side of the selected meridian.
